"""
Phase 1: 文档分块
使用父子分块策略处理文档，生成全量chunks.jsonl和按PDF拆分的分块目录
"""
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, get_path, setup_logger, read_jsonl, write_jsonl
from src.chunking import ParentChildChunker


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_multimodal_data(multimodal_file: Path) -> list:
    """加载多模态数据"""
    return read_jsonl(multimodal_file)


def extract_full_text(doc_data: dict, chunker: ParentChildChunker) -> str:
    """从多模态数据中提取完整文本"""
    parsed_data = doc_data.get("parsed_data", [])
    if isinstance(parsed_data, list):
        return chunker._extract_text_from_blocks(parsed_data)
    if isinstance(parsed_data, dict):
        return parsed_data.get("text", "")
    return str(parsed_data)


def collect_images(doc_output_dir: Path) -> list:
    """收集MinerU解析目录下的图片文件"""
    if not doc_output_dir.exists():
        return []
    return [
        image_path
        for image_path in doc_output_dir.rglob("*")
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
    ]


def save_document_chunks(doc_chunks: dict, chunks_output_dir: Path, source_output_dir: Path):
    """按PDF单独保存父块、子块和图片清单"""
    document_name = doc_chunks["document_name"]
    doc_dir = chunks_output_dir / document_name
    doc_dir.mkdir(parents=True, exist_ok=True)

    parent_chunks = doc_chunks["parent_chunks"]
    child_chunks = doc_chunks["child_chunks"]
    write_jsonl(parent_chunks, doc_dir / "parent_chunks.jsonl", pretty=True)
    write_jsonl(child_chunks, doc_dir / "child_chunks.jsonl", pretty=True)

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
    }
    write_jsonl([manifest], doc_dir / "images_manifest.jsonl", pretty=True)


def main():
    """主函数"""
    logger = setup_logger()
    logger.info("=" * 60)
    logger.info("Phase 1: 父子分块")
    logger.info("=" * 60)

    config = load_config()
    logger.info("配置文件加载成功")

    multimodal_dir = get_path(config, 'processed_multimodal')
    chunks_output_dir = get_path(config, 'processed_chunks')

    multimodal_file = multimodal_dir / "multimodal.jsonl"
    logger.info(f"读取多模态数据: {multimodal_file}")
    multimodal_data = load_multimodal_data(multimodal_file)
    logger.info(f"加载了 {len(multimodal_data)} 个文档的数据")

    chunking_config = config['chunking']
    parent_config = chunking_config['parent']
    child_config = chunking_config['child']

    logger.info("初始化父子分块器...")
    logger.info(f"父块配置: {parent_config['min_size']}-{parent_config['max_size']} tokens, "
                f"overlap={parent_config['overlap']}")
    logger.info(f"子块配置: {child_config['min_size']}-{child_config['max_size']} tokens, "
                f"overlap={child_config['overlap']}")

    chunker = ParentChildChunker(
        parent_min_size=parent_config['min_size'],
        parent_max_size=parent_config['max_size'],
        parent_overlap=parent_config['overlap'],
        child_min_size=child_config['min_size'],
        child_max_size=child_config['max_size'],
        child_overlap=child_config['overlap']
    )

    logger.info("开始按PDF单独分块...")
    chunks_data = []
    for doc_data in multimodal_data:
        document_name = doc_data.get('document_name', 'unknown')
        full_text = extract_full_text(doc_data, chunker)
        if not full_text:
            logger.warning(f"文档 {document_name} 没有提取到文本")
            continue

        source_output_dir = Path(doc_data.get('output_dir', ''))
        image_paths = collect_images(source_output_dir)
        metadata = {
            'source_path': doc_data.get('source_path', ''),
            'mineru_output_dir': str(source_output_dir),
            'image_count': len(image_paths),
            'has_images': bool(image_paths),
            'has_multimodal': 'multimodal_enhancements' in str(doc_data.get('parsed_data', {})),
        }

        chunks = chunker.chunk_document(document_name, full_text, metadata)
        doc_chunks = {
            'document_name': document_name,
            'parent_chunks': [asdict(chunk) for chunk in chunks['parents']],
            'child_chunks': [asdict(chunk) for chunk in chunks['children']],
        }
        save_document_chunks(doc_chunks, chunks_output_dir, source_output_dir)
        chunks_data.append(doc_chunks)

    output_file = chunks_output_dir / "chunks.jsonl"
    write_jsonl(chunks_data, output_file, pretty=True)

    total_parents = sum(len(doc['parent_chunks']) for doc in chunks_data)
    total_children = sum(len(doc['child_chunks']) for doc in chunks_data)

    logger.info("=" * 60)
    logger.info("分块完成!")
    logger.info(f"处理文档数: {len(chunks_data)}")
    logger.info(f"总父块数: {total_parents}")
    logger.info(f"总子块数: {total_children}")
    logger.info(f"全量输出文件: {output_file}")
    logger.info(f"单PDF分块目录: {chunks_output_dir}/<document_name>/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
