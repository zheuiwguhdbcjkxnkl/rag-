"""Phase 1 V2: 文档分块与语义融合"""
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, get_path, setup_logger, read_jsonl, write_jsonl
from src.chunking import SemanticMergeChunker


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_multimodal_data(multimodal_file: Path) -> list:
    return read_jsonl(multimodal_file)


def extract_full_text(doc_data: dict, chunker: SemanticMergeChunker) -> str:
    parsed_data = doc_data.get("parsed_data", [])
    if isinstance(parsed_data, list):
        return chunker._extract_text_from_blocks(parsed_data)
    if isinstance(parsed_data, dict):
        return parsed_data.get("text", "")
    return str(parsed_data)


def collect_images(doc_output_dir: Path) -> list:
    if not doc_output_dir.exists():
        return []
    return [
        image_path
        for image_path in doc_output_dir.rglob("*")
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
    ]


def save_document_chunks(doc_chunks: dict, chunks_output_dir: Path, source_output_dir: Path):
    document_name = doc_chunks["document_name"]
    doc_dir = chunks_output_dir / document_name
    doc_dir.mkdir(parents=True, exist_ok=True)

    parent_chunks = doc_chunks["parent_chunks"]
    child_chunks = doc_chunks["child_chunks"]
    merge_pairs = doc_chunks.get("merge_pairs", [])
    candidate_pairs = doc_chunks.get("candidate_pairs", [])

    write_jsonl(parent_chunks, doc_dir / "parent_chunks.jsonl", pretty=True)
    write_jsonl(child_chunks, doc_dir / "child_chunks.jsonl", pretty=True)
    write_jsonl(merge_pairs, doc_dir / "semantic_merge_pairs.jsonl", pretty=True)
    write_jsonl(candidate_pairs, doc_dir / "semantic_merge_candidates.jsonl", pretty=True)

    source_images = collect_images(source_output_dir)
    image_dir = doc_dir / "images"
    copied_images = []
    if source_images:
        image_dir.mkdir(parents=True, exist_ok=True)
        for image_path in source_images:
            target_path = image_dir / image_path.name
            shutil.copy2(image_path, target_path)
            copied_images.append(str(target_path))

    manifest = {
        "document_name": document_name,
        "source_output_dir": str(source_output_dir),
        "image_count": len(copied_images),
        "images_dir": str(image_dir) if copied_images else "",
        "images": copied_images,
        "note": "当前MinerU解析产物中未发现图片文件" if not copied_images else "图片已复制到本目录images文件夹",
        "semantic_merge_enabled": True,
    }
    write_jsonl([manifest], doc_dir / "images_manifest.jsonl", pretty=True)


def main():
    logger = setup_logger()
    logger.info("=" * 60)
    logger.info("Phase 1 V2: 父子分块 + 语义融合")
    logger.info("=" * 60)

    config = load_config("configs/v2_semantic_merge_config.yaml")
    logger.info("V2配置文件加载成功")

    multimodal_dir = get_path(config, "processed_multimodal")
    chunks_output_dir = get_path(config, "processed_chunks")

    multimodal_file = multimodal_dir / "multimodal.jsonl"
    logger.info(f"读取多模态数据: {multimodal_file}")
    multimodal_data = load_multimodal_data(multimodal_file)
    logger.info(f"加载了 {len(multimodal_data)} 个文档的数据")

    chunking_config = config["chunking"]
    parent_config = chunking_config["parent"]
    child_config = chunking_config["child"]
    semantic_config = chunking_config["semantic_merge"]
    embedding_config = config["embedding"]

    logger.info("初始化语义融合分块器...")
    logger.info(
        f"父块配置: {parent_config['min_size']}-{parent_config['max_size']} tokens, overlap={parent_config['overlap']}"
    )
    logger.info(
        f"子块配置: {child_config['min_size']}-{child_config['max_size']} tokens, overlap={child_config['overlap']}"
    )
    logger.info(
        f"语义融合配置: threshold={semantic_config['similarity_threshold']}, min_merge_tokens={semantic_config['min_merge_tokens']}, max_merge_tokens={semantic_config['max_merge_tokens']}"
    )

    chunker = SemanticMergeChunker(
        parent_min_size=parent_config["min_size"],
        parent_max_size=parent_config["max_size"],
        parent_overlap=parent_config["overlap"],
        child_min_size=child_config["min_size"],
        child_max_size=child_config["max_size"],
        child_overlap=child_config["overlap"],
        similarity_threshold=semantic_config["similarity_threshold"],
        min_merge_tokens=semantic_config["min_merge_tokens"],
        max_merge_tokens=semantic_config["max_merge_tokens"],
        embedding_model_name=embedding_config["model_name"],
        device=embedding_config["device"],
    )

    logger.info("开始按PDF单独分块并融合...")
    chunks_data = []
    summary_rows = []

    for doc_data in multimodal_data:
        document_name = doc_data.get("document_name", "unknown")
        full_text = extract_full_text(doc_data, chunker)
        if not full_text:
            logger.warning(f"文档 {document_name} 没有提取到文本")
            continue

        source_output_dir = Path(doc_data.get("output_dir", ""))
        image_paths = collect_images(source_output_dir)
        metadata = {
            "source_path": doc_data.get("source_path", ""),
            "mineru_output_dir": str(source_output_dir),
            "image_count": len(image_paths),
            "has_images": bool(image_paths),
            "has_multimodal": "multimodal_enhancements" in str(doc_data.get("parsed_data", {})),
            "semantic_merge_enabled": True,
            "semantic_merge_threshold": semantic_config["similarity_threshold"],
        }

        chunks = chunker.chunk_document(document_name, full_text, metadata)
        doc_chunks = {
            "document_name": document_name,
            "parent_chunks": [asdict(chunk) for chunk in chunks["parents"]],
            "child_chunks": [asdict(chunk) for chunk in chunks["children"]],
            "merge_pairs": chunks.get("merge_pairs", []),
            "candidate_pairs": chunks.get("candidate_pairs", []),
        }
        save_document_chunks(doc_chunks, chunks_output_dir, source_output_dir)
        chunks_data.append(doc_chunks)

        summary_rows.append(
            {
                "document_name": document_name,
                "parent_count": len(doc_chunks["parent_chunks"]),
                "child_count": len(doc_chunks["child_chunks"]),
                "merge_pair_count": len(doc_chunks["merge_pairs"]),
                "candidate_pair_count": len(doc_chunks["candidate_pairs"]),
                "similarity_threshold": semantic_config["similarity_threshold"],
                "max_merge_tokens": semantic_config["max_merge_tokens"],
            }
        )

    output_file = chunks_output_dir / "chunks.jsonl"
    write_jsonl(chunks_data, output_file, pretty=True)
    write_jsonl(summary_rows, chunks_output_dir / "chunk_summary.jsonl", pretty=True)

    total_parents = sum(len(doc["parent_chunks"]) for doc in chunks_data)
    total_children = sum(len(doc["child_chunks"]) for doc in chunks_data)
    total_merge_pairs = sum(len(doc.get("merge_pairs", [])) for doc in chunks_data)

    logger.info("=" * 60)
    logger.info("V2 分块完成!")
    logger.info(f"处理文档数: {len(chunks_data)}")
    logger.info(f"总父块数: {total_parents}")
    logger.info(f"总融合后子块数: {total_children}")
    logger.info(f"总融合对数: {total_merge_pairs}")
    logger.info(f"全量输出文件: {output_file}")
    logger.info(f"单PDF分块目录: {chunks_output_dir}/<document_name>/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
