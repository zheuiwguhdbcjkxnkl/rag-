"""V1/V2 retrieval-only 对比评估"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.embedding import BGEEmbedder
from src.rag import Retriever
from src.utils import load_config, get_path, read_jsonl, write_jsonl, setup_logger
from src.vectorstore import ChromaStore


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def extract_keywords(texts: List[str], max_keywords: int = 12) -> List[str]:
    joined = "\n".join(texts)
    candidates = []
    patterns = [
        r"\d+(?:\.\d+)?%",
        r"\d+(?:\.\d+)?亿元",
        r"\d+(?:\.\d+)?百万元",
        r"\d+(?:\.\d+)?万千瓦",
        r"\d+(?:\.\d+)?元",
        r"[A-Za-z]+(?:-[A-Za-z]+)?",
        r"[一-龥]{4,12}",
    ]
    for pattern in patterns:
        for match in re.findall(pattern, joined):
            if len(match) >= 2 and match not in candidates:
                candidates.append(match)
            if len(candidates) >= max_keywords:
                return candidates
    return candidates


def keyword_hit_rate(keywords: List[str], retrieved_texts: List[str]) -> float:
    if not keywords:
        return 0.0
    retrieved = normalize_text("\n".join(retrieved_texts))
    hits = sum(1 for keyword in keywords if normalize_text(keyword) in retrieved)
    return hits / len(keywords)


def document_hit(expected_document: str, results: List[Dict[str, Any]]) -> bool:
    if not expected_document:
        return False
    normalized_expected = expected_document.replace(".pdf", "")
    for result in results:
        doc_name = result.get("metadata", {}).get("document_name", "")
        if normalized_expected in doc_name or doc_name in normalized_expected:
            return True
    return False


def build_retriever(config_path: str) -> Retriever:
    config = load_config(config_path)
    embedding_config = config["embedding"]
    vectorstore_config = config["vectorstore"]
    retrieval_config = config["retrieval"]

    embedder = BGEEmbedder(
        model_name=embedding_config["model_name"],
        device=embedding_config["device"],
        batch_size=embedding_config["batch_size"],
    )
    store = ChromaStore(
        persist_directory=str(get_path(config, "chroma_db")),
        collection_name=vectorstore_config["collection_name"],
        distance_metric=vectorstore_config["distance_metric"],
    )
    return Retriever(
        vectorstore=store,
        embedder=embedder,
        top_k=retrieval_config["top_k"],
        score_threshold=retrieval_config["score_threshold"],
    )


def evaluate_item(item: Dict[str, Any], retriever: Retriever) -> Dict[str, Any]:
    results = retriever.retrieve(item["question"])
    retrieved_texts = [result.get("text", "") for result in results]
    keywords = extract_keywords(item.get("contexts", []) + [item.get("ground_truth", "")])
    expected_document = item.get("metadata", {}).get("document_name") or item.get("metadata", {}).get("source_doc", "")
    return {
        "id": item.get("id"),
        "difficulty": item.get("difficulty"),
        "type": item.get("metadata", {}).get("type"),
        "question": item["question"],
        "expected_document": expected_document,
        "document_hit": document_hit(expected_document, results),
        "keyword_hit_rate": keyword_hit_rate(keywords, retrieved_texts),
        "keywords": keywords,
        "retrieved": [
            {
                "rank": index + 1,
                "id": result.get("id"),
                "document_name": result.get("metadata", {}).get("document_name"),
                "score": result.get("score"),
                "text_preview": result.get("text", "")[:280],
            }
            for index, result in enumerate(results)
        ],
    }


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    rates = [item["keyword_hit_rate"] for item in results]
    doc_hits = [item["document_hit"] for item in results]
    by_difficulty = {}
    for item in results:
        difficulty = item.get("difficulty", "unknown")
        by_difficulty.setdefault(difficulty, []).append(item)
    return {
        "sample_count": len(results),
        "document_hit_rate": sum(doc_hits) / len(doc_hits) if doc_hits else 0,
        "keyword_hit_rate_avg": statistics.mean(rates) if rates else 0,
        "keyword_hit_rate_median": statistics.median(rates) if rates else 0,
        "by_difficulty": {
            difficulty: {
                "count": len(items),
                "document_hit_rate": sum(item["document_hit"] for item in items) / len(items),
                "keyword_hit_rate_avg": statistics.mean(item["keyword_hit_rate"] for item in items),
            }
            for difficulty, items in by_difficulty.items()
        },
    }


def write_report(v1_summary: Dict[str, Any], v2_summary: Dict[str, Any], comparisons: List[Dict[str, Any]], output_file: Path):
    improved = [item for item in comparisons if item["delta_keyword_hit_rate"] > 0.05]
    regressed = [item for item in comparisons if item["delta_keyword_hit_rate"] < -0.05]
    same = len(comparisons) - len(improved) - len(regressed)

    lines = [
        "# v1/v2 Retrieval-Only 对比报告",
        "",
        "- 评估目标：只比较检索层，不调用 DeepSeek，不运行 RAGAS",
        "- 测试集：`data/test_dataset.jsonl` 全量 50 题",
        "- v1：原始 child chunks，598 向量",
        "- v2：semantic merge child chunks，阈值 `0.85`，480 向量",
        "- 检索参数：`top_k=3`，同一 BGE-large-zh-v1.5",
        "",
        "## 一、总体结果",
        "",
        "| 版本 | 文档命中率 | 关键词命中均值 | 关键词命中中位数 |",
        "|---|---:|---:|---:|",
        f"| v1 | {v1_summary['document_hit_rate']:.2%} | {v1_summary['keyword_hit_rate_avg']:.2%} | {v1_summary['keyword_hit_rate_median']:.2%} |",
        f"| v2 | {v2_summary['document_hit_rate']:.2%} | {v2_summary['keyword_hit_rate_avg']:.2%} | {v2_summary['keyword_hit_rate_median']:.2%} |",
        "",
        "## 二、变化统计",
        "",
        f"- 明显改善样本：{len(improved)}",
        f"- 明显退化样本：{len(regressed)}",
        f"- 基本持平样本：{same}",
        "",
        "## 三、按难度统计",
        "",
        "| 难度 | v1 关键词命中均值 | v2 关键词命中均值 | v1 文档命中率 | v2 文档命中率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for difficulty in ["easy", "medium", "hard"]:
        if difficulty in v1_summary["by_difficulty"] and difficulty in v2_summary["by_difficulty"]:
            v1_row = v1_summary["by_difficulty"][difficulty]
            v2_row = v2_summary["by_difficulty"][difficulty]
            lines.append(
                f"| {difficulty} | {v1_row['keyword_hit_rate_avg']:.2%} | {v2_row['keyword_hit_rate_avg']:.2%} | "
                f"{v1_row['document_hit_rate']:.2%} | {v2_row['document_hit_rate']:.2%} |"
            )

    lines.extend([
        "",
        "## 四、明显改善样本 Top 10",
        "",
        "| ID | 难度 | 问题 | v1 | v2 | 差值 |",
        "|---|---|---|---:|---:|---:|",
    ])
    for item in sorted(improved, key=lambda row: row["delta_keyword_hit_rate"], reverse=True)[:10]:
        question = item["question"].replace("|", " ")[:40]
        lines.append(
            f"| {item['id']} | {item['difficulty']} | {question} | "
            f"{item['v1_keyword_hit_rate']:.2%} | {item['v2_keyword_hit_rate']:.2%} | {item['delta_keyword_hit_rate']:.2%} |"
        )

    lines.extend([
        "",
        "## 五、明显退化样本 Top 10",
        "",
        "| ID | 难度 | 问题 | v1 | v2 | 差值 |",
        "|---|---|---|---:|---:|---:|",
    ])
    for item in sorted(regressed, key=lambda row: row["delta_keyword_hit_rate"])[:10]:
        question = item["question"].replace("|", " ")[:40]
        lines.append(
            f"| {item['id']} | {item['difficulty']} | {question} | "
            f"{item['v1_keyword_hit_rate']:.2%} | {item['v2_keyword_hit_rate']:.2%} | {item['delta_keyword_hit_rate']:.2%} |"
        )

    lines.extend([
        "",
        "## 六、架构判断",
        "",
        "retrieval-only 是弱监督检查，不能替代 RAGAS，但可以用于判断是否存在明显检索退化。",
        "如果 v2 在关键词命中均值、文档命中率或 hard 样本上没有明显退化，可以进入完整 RAGAS。",
    ])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    logger = setup_logger()
    test_items = read_jsonl(project_root / "data" / "test_dataset.jsonl")
    logger.info(f"加载测试集: {len(test_items)}")

    v1_retriever = build_retriever("configs/baseline_config.yaml")
    v2_retriever = build_retriever("configs/v2_semantic_merge_config.yaml")

    v1_results = []
    v2_results = []
    comparisons = []
    for item in test_items:
        v1_result = evaluate_item(item, v1_retriever)
        v2_result = evaluate_item(item, v2_retriever)
        v1_results.append(v1_result)
        v2_results.append(v2_result)
        comparisons.append(
            {
                "id": item.get("id"),
                "difficulty": item.get("difficulty"),
                "type": item.get("metadata", {}).get("type"),
                "question": item["question"],
                "v1_document_hit": v1_result["document_hit"],
                "v2_document_hit": v2_result["document_hit"],
                "v1_keyword_hit_rate": v1_result["keyword_hit_rate"],
                "v2_keyword_hit_rate": v2_result["keyword_hit_rate"],
                "delta_keyword_hit_rate": v2_result["keyword_hit_rate"] - v1_result["keyword_hit_rate"],
                "v1_retrieved": v1_result["retrieved"],
                "v2_retrieved": v2_result["retrieved"],
            }
        )

    output_dir = project_root / "reports" / "v2_semantic_merge" / "retrieval_only"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(v1_results, output_dir / "v1_retrieval_results.jsonl", pretty=True)
    write_jsonl(v2_results, output_dir / "v2_retrieval_results.jsonl", pretty=True)
    write_jsonl(comparisons, output_dir / "v1_vs_v2_retrieval_comparison.jsonl", pretty=True)

    v1_summary = summarize(v1_results)
    v2_summary = summarize(v2_results)
    summary = {"v1": v1_summary, "v2": v2_summary}
    (output_dir / "retrieval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(v1_summary, v2_summary, comparisons, project_root / "reports" / "v2_semantic_merge" / "retrieval_only_report.md")
    logger.info("retrieval-only 对比完成")


if __name__ == "__main__":
    main()
