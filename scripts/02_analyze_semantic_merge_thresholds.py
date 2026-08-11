"""V2语义融合阈值消融分析"""
import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, get_path, read_jsonl, write_jsonl, setup_logger
from src.chunking import SemanticMergeChunker


def extract_full_text(doc_data: dict, chunker: SemanticMergeChunker) -> str:
    parsed_data = doc_data.get("parsed_data", [])
    if isinstance(parsed_data, list):
        return chunker._extract_text_from_blocks(parsed_data)
    if isinstance(parsed_data, dict):
        return parsed_data.get("text", "")
    return str(parsed_data)


def percentile(values: List[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * ratio)))
    return ordered[index]


def summarize_chunks(threshold: float, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    children = []
    parents = []
    merge_pairs = []
    candidate_pairs = []
    doc_rows = []

    for doc in docs:
        doc_children = doc.get("child_chunks", [])
        doc_parents = doc.get("parent_chunks", [])
        doc_merge_pairs = doc.get("merge_pairs", [])
        doc_candidate_pairs = doc.get("candidate_pairs", [])
        lengths = [len(child.get("text", "")) for child in doc_children]
        token_lengths = [child.get("end_pos", 0) - child.get("start_pos", 0) for child in doc_children]
        doc_rows.append(
            {
                "document_name": doc["document_name"],
                "parent_count": len(doc_parents),
                "child_count": len(doc_children),
                "merged_child_count": sum(bool(child.get("metadata", {}).get("semantic_merged")) for child in doc_children),
                "merge_pair_count": len(doc_merge_pairs),
                "candidate_pair_count": len(doc_candidate_pairs),
                "child_chars_median": statistics.median(lengths) if lengths else 0,
                "child_chars_max": max(lengths) if lengths else 0,
                "child_tokens_median": statistics.median(token_lengths) if token_lengths else 0,
                "child_tokens_max": max(token_lengths) if token_lengths else 0,
            }
        )
        children.extend(doc_children)
        parents.extend(doc_parents)
        merge_pairs.extend(doc_merge_pairs)
        candidate_pairs.extend(doc_candidate_pairs)

    similarities = [pair["similarity"] for pair in candidate_pairs if pair.get("similarity") is not None]
    merged_similarities = [pair["similarity"] for pair in merge_pairs if pair.get("similarity") is not None]
    child_texts = [child.get("text", "") for child in children]
    child_ids = [child.get("chunk_id", "") for child in children]
    parent_ids = {parent.get("chunk_id") for parent in parents}
    child_lengths = [len(text) for text in child_texts]
    child_token_lengths = [child.get("end_pos", 0) - child.get("start_pos", 0) for child in children]

    return {
        "threshold": threshold,
        "document_count": len(docs),
        "parent_count": len(parents),
        "child_count": len(children),
        "merge_pair_count": len(merge_pairs),
        "candidate_pair_count": len(candidate_pairs),
        "merged_child_count": sum(bool(child.get("metadata", {}).get("semantic_merged")) for child in children),
        "child_reduction_vs_v1": 598 - len(children),
        "child_reduction_rate_vs_v1": round((598 - len(children)) / 598, 4),
        "similarity_min": min(similarities) if similarities else None,
        "similarity_p25": percentile(similarities, 0.25),
        "similarity_median": statistics.median(similarities) if similarities else None,
        "similarity_p75": percentile(similarities, 0.75),
        "similarity_max": max(similarities) if similarities else None,
        "merged_similarity_min": min(merged_similarities) if merged_similarities else None,
        "merged_similarity_median": statistics.median(merged_similarities) if merged_similarities else None,
        "merged_similarity_max": max(merged_similarities) if merged_similarities else None,
        "child_chars_min": min(child_lengths) if child_lengths else 0,
        "child_chars_median": statistics.median(child_lengths) if child_lengths else 0,
        "child_chars_max": max(child_lengths) if child_lengths else 0,
        "child_tokens_min": min(child_token_lengths) if child_token_lengths else 0,
        "child_tokens_median": statistics.median(child_token_lengths) if child_token_lengths else 0,
        "child_tokens_max": max(child_token_lengths) if child_token_lengths else 0,
        "empty_children": sum(not text.strip() for text in child_texts),
        "duplicate_child_ids": len(child_ids) - len(set(child_ids)),
        "duplicate_child_texts": len(child_texts) - len(set(child_texts)),
        "orphan_parent_ids": sum(child.get("parent_id") not in parent_ids for child in children),
        "documents": doc_rows,
    }


def run_threshold(config: Dict[str, Any], multimodal_data: List[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
    chunking_config = config["chunking"]
    parent_config = chunking_config["parent"]
    child_config = chunking_config["child"]
    semantic_config = chunking_config["semantic_merge"]
    embedding_config = config["embedding"]

    chunker = SemanticMergeChunker(
        parent_min_size=parent_config["min_size"],
        parent_max_size=parent_config["max_size"],
        parent_overlap=parent_config["overlap"],
        child_min_size=child_config["min_size"],
        child_max_size=child_config["max_size"],
        child_overlap=child_config["overlap"],
        similarity_threshold=threshold,
        min_merge_tokens=semantic_config["min_merge_tokens"],
        max_merge_tokens=semantic_config["max_merge_tokens"],
        embedding_model_name=embedding_config["model_name"],
        device=embedding_config["device"],
    )

    chunks_data = []
    for doc_data in multimodal_data:
        document_name = doc_data.get("document_name", "unknown")
        full_text = extract_full_text(doc_data, chunker)
        if not full_text:
            continue
        metadata = {
            "source_path": doc_data.get("source_path", ""),
            "mineru_output_dir": str(Path(doc_data.get("output_dir", ""))),
            "semantic_merge_enabled": True,
            "semantic_merge_threshold": threshold,
        }
        chunks = chunker.chunk_document(document_name, full_text, metadata)
        chunks_data.append(
            {
                "document_name": document_name,
                "parent_chunks": [asdict(chunk) for chunk in chunks["parents"]],
                "child_chunks": [asdict(chunk) for chunk in chunks["children"]],
                "merge_pairs": chunks.get("merge_pairs", []),
                "candidate_pairs": chunks.get("candidate_pairs", []),
            }
        )
    return chunks_data


def write_markdown_report(summaries: List[Dict[str, Any]], output_file: Path):
    lines = [
        "# v2 语义融合阈值消融分析报告",
        "",
        "- 实验对象：同一 parent 内相邻 child chunks",
        "- 相似度模型：配置中的 BGE-large-zh-v1.5",
        "- 长度限制：融合后不超过 `max_merge_tokens=600`",
        "- 实验目的：先校准语义融合阈值，不构建向量库，不运行 RAGAS",
        "",
        "## 一、总体结果",
        "",
        "| 阈值 | Child 数 | 融合次数 | 减少比例 | 相似度中位数 | 已融合最低相似度 | Child token 中位数 | Child token 最大值 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item['threshold']:.2f} | {item['child_count']} | {item['merge_pair_count']} | "
            f"{item['child_reduction_rate_vs_v1']:.2%} | {item['similarity_median']:.4f} | "
            f"{item['merged_similarity_min']:.4f} | {item['child_tokens_median']} | {item['child_tokens_max']} |"
        )

    lines.extend([
        "",
        "## 二、质量检查",
        "",
        "| 阈值 | 空块 | 重复ID | 重复文本 | 孤儿 parent_id |",
        "|---:|---:|---:|---:|---:|",
    ])
    for item in summaries:
        lines.append(
            f"| {item['threshold']:.2f} | {item['empty_children']} | {item['duplicate_child_ids']} | "
            f"{item['duplicate_child_texts']} | {item['orphan_parent_ids']} |"
        )

    lines.extend([
        "",
        "## 三、架构判断",
        "",
        "`0.70` 不建议直接作为最终阈值，因为它会显著减少 child 数量，且需要和更高阈值比较后再确定是否过度融合。",
        "当前建议优先关注 `0.75` 和 `0.80`：前者保留更多融合收益，后者更保守，更适合先进入小规模检索验证。",
        "",
        "## 四、下一步",
        "",
        "1. 抽样检查 `0.75` 和 `0.80` 的融合样例。",
        "2. 选择一个正式 v2 阈值。",
        "3. 再构建独立 Chroma 向量库。",
        "4. 最后运行完整 RAGAS 和 badcase 对比。",
    ])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    logger = setup_logger()
    config = load_config("configs/v2_semantic_merge_config.yaml")
    multimodal_file = get_path(config, "processed_multimodal") / "multimodal.jsonl"
    multimodal_data = read_jsonl(multimodal_file)
    thresholds = config["chunking"]["semantic_merge"]["candidate_thresholds"]
    output_dir = project_root / "experiments" / "v2_semantic_merge" / "threshold_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for threshold in thresholds:
        logger.info(f"开始阈值消融: threshold={threshold}")
        chunks_data = run_threshold(config, multimodal_data, float(threshold))
        threshold_dir = output_dir / f"threshold_{threshold:.2f}"
        threshold_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(chunks_data, threshold_dir / "chunks.jsonl", pretty=True)
        summary = summarize_chunks(float(threshold), chunks_data)
        summaries.append(summary)
        write_jsonl([summary], threshold_dir / "summary.jsonl", pretty=True)

    write_jsonl(summaries, output_dir / "threshold_ablation_summary.jsonl", pretty=True)
    write_markdown_report(summaries, project_root / "reports" / "v2_semantic_merge" / "threshold_ablation_report.md")
    logger.info("阈值消融完成")


if __name__ == "__main__":
    main()
