"""Phase 2 V2: 构建语义融合向量库"""
import sys
from pathlib import Path
from tqdm import tqdm

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, get_path, setup_logger, read_jsonl
from src.embedding import BGEEmbedder
from src.vectorstore import ChromaStore


def load_chunks_data(chunks_file: Path) -> list:
    return read_jsonl(chunks_file)


def main():
    logger = setup_logger()
    logger.info("=" * 60)
    logger.info("Phase 2 V2: 构建语义融合向量库")
    logger.info("=" * 60)

    config = load_config("configs/v2_semantic_merge_config.yaml")
    logger.info("V2配置文件加载成功")

    chunks_dir = get_path(config, "processed_chunks")
    chroma_db_path = get_path(config, "chroma_db")

    chunks_file = chunks_dir / "chunks.jsonl"
    logger.info(f"读取分块数据: {chunks_file}")
    chunks_data = load_chunks_data(chunks_file)
    logger.info(f"加载了 {len(chunks_data)} 个文档的分块数据")

    all_child_chunks = []
    for doc_data in chunks_data:
        child_chunks = doc_data.get("child_chunks", [])
        all_child_chunks.extend(child_chunks)

    logger.info(f"总共 {len(all_child_chunks)} 个融合后子块需要向量化")

    chunk_ids = [chunk["chunk_id"] for chunk in all_child_chunks]
    chunk_texts = [chunk["text"] for chunk in all_child_chunks]
    chunk_metadatas = []

    for chunk in all_child_chunks:
        metadata = {
            "document_name": chunk["document_name"],
            "chunk_type": chunk["chunk_type"],
            "parent_id": chunk.get("parent_id", ""),
            "start_pos": chunk["start_pos"],
            "end_pos": chunk["end_pos"],
        }
        if "metadata" in chunk and isinstance(chunk["metadata"], dict):
            for key, value in chunk["metadata"].items():
                if isinstance(value, (str, int, float, bool)):
                    metadata[key] = value
        chunk_metadatas.append(metadata)

    embedding_config = config["embedding"]
    logger.info(f"初始化BGE模型: {embedding_config['model_name']}")

    embedder = BGEEmbedder(
        model_name=embedding_config["model_name"],
        device=embedding_config["device"],
        batch_size=embedding_config["batch_size"],
    )

    logger.info("开始向量化融合后子块...")
    embeddings = embedder.embed_documents(chunk_texts, show_progress=True)
    logger.info(f"向量化完成，生成 {len(embeddings)} 个向量")

    vectorstore_config = config["vectorstore"]
    collection_name = vectorstore_config["collection_name"]
    logger.info(f"初始化Chroma向量库: {chroma_db_path}")

    store = ChromaStore(
        persist_directory=str(chroma_db_path),
        collection_name=collection_name,
        distance_metric=vectorstore_config["distance_metric"],
    )

    existing_count = store.get_collection_stats()["count"]
    if existing_count > 0:
        logger.info(f"清空已有集合 {collection_name}: {existing_count} 条旧记录")
        store.delete_collection()
        store = ChromaStore(
            persist_directory=str(chroma_db_path),
            collection_name=collection_name,
            distance_metric=vectorstore_config["distance_metric"],
        )

    logger.info("添加向量到Chroma...")
    batch_size = 100
    for start in tqdm(range(0, len(chunk_ids), batch_size), desc="写入向量库"):
        end = min(start + batch_size, len(chunk_ids))
        store.add_documents(
            ids=chunk_ids[start:end],
            embeddings=embeddings[start:end],
            documents=chunk_texts[start:end],
            metadatas=chunk_metadatas[start:end],
        )

    stats = store.get_collection_stats()

    logger.info("=" * 60)
    logger.info("V2向量库构建完成!")
    logger.info(f"集合名称: {stats['name']}")
    logger.info(f"文档数量: {stats['count']}")
    logger.info(f"存储路径: {stats['persist_directory']}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
