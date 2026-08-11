"""
Phase 2: 构建向量库
使用BGE模型对子块进行向量化，存入Chroma向量库
"""
import sys
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, get_path, setup_logger, read_jsonl
from src.embedding import BGEEmbedder
from src.vectorstore import ChromaStore


def load_chunks_data(chunks_file: Path) -> list:
    """加载分块数据"""
    return read_jsonl(chunks_file)


def main():
    """主函数"""
    # 初始化日志
    logger = setup_logger()
    logger.info("=" * 60)
    logger.info("Phase 2: 构建向量库")
    logger.info("=" * 60)

    # 加载配置
    config = load_config()
    logger.info("配置文件加载成功")

    # 获取路径
    chunks_dir = get_path(config, 'processed_chunks')
    chroma_db_path = get_path(config, 'chroma_db')

    # 读取分块数据
    chunks_file = chunks_dir / "chunks.jsonl"
    logger.info(f"读取分块数据: {chunks_file}")
    chunks_data = load_chunks_data(chunks_file)
    logger.info(f"加载了 {len(chunks_data)} 个文档的分块数据")

    # 提取所有子块
    all_child_chunks = []
    for doc_data in chunks_data:
        child_chunks = doc_data.get('child_chunks', [])
        all_child_chunks.extend(child_chunks)

    logger.info(f"总共 {len(all_child_chunks)} 个子块需要向量化")

    # 准备数据
    chunk_ids = [chunk['chunk_id'] for chunk in all_child_chunks]
    chunk_texts = [chunk['text'] for chunk in all_child_chunks]
    chunk_metadatas = []

    for chunk in all_child_chunks:
        metadata = {
            'document_name': chunk['document_name'],
            'chunk_type': chunk['chunk_type'],
            'parent_id': chunk.get('parent_id', ''),
            'start_pos': chunk['start_pos'],
            'end_pos': chunk['end_pos']
        }
        # 添加额外的metadata
        if 'metadata' in chunk and isinstance(chunk['metadata'], dict):
            for k, v in chunk['metadata'].items():
                if isinstance(v, (str, int, float, bool)):
                    metadata[k] = v

        chunk_metadatas.append(metadata)

    # 初始化BGE Embedder
    embedding_config = config['embedding']
    logger.info(f"初始化BGE模型: {embedding_config['model_name']}")

    embedder = BGEEmbedder(
        model_name=embedding_config['model_name'],
        device=embedding_config['device'],
        batch_size=embedding_config['batch_size']
    )

    # 向量化
    logger.info("开始向量化子块...")
    embeddings = embedder.embed_documents(chunk_texts, show_progress=True)
    logger.info(f"向量化完成，生成 {len(embeddings)} 个向量")

    # 初始化Chroma向量库
    vectorstore_config = config['vectorstore']
    collection_name = vectorstore_config['collection_name']
    logger.info(f"初始化Chroma向量库: {chroma_db_path}")

    store = ChromaStore(
        persist_directory=str(chroma_db_path),
        collection_name=collection_name,
        distance_metric=vectorstore_config['distance_metric']
    )

    existing_count = store.get_collection_stats()['count']
    if existing_count > 0:
        logger.info(f"清空已有集合 {collection_name}: {existing_count} 条旧记录")
        store.delete_collection()
        store = ChromaStore(
            persist_directory=str(chroma_db_path),
            collection_name=collection_name,
            distance_metric=vectorstore_config['distance_metric']
        )

    # 批量添加到向量库
    logger.info("添加向量到Chroma...")
    batch_size = 100
    for i in tqdm(range(0, len(chunk_ids), batch_size), desc="写入向量库"):
        batch_end = min(i + batch_size, len(chunk_ids))

        store.add_documents(
            ids=chunk_ids[i:batch_end],
            embeddings=embeddings[i:batch_end],
            documents=chunk_texts[i:batch_end],
            metadatas=chunk_metadatas[i:batch_end]
        )

    # 统计信息
    stats = store.get_collection_stats()

    logger.info("=" * 60)
    logger.info("向量库构建完成!")
    logger.info(f"集合名称: {stats['name']}")
    logger.info(f"文档数量: {stats['count']}")
    logger.info(f"存储路径: {stats['persist_directory']}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
