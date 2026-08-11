"""V3 retrieval-only 分阶段对比评估"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.embedding import BGEEmbedder
from src.rag import Retriever
from src.retrieval import BM25Retriever, ContextExpander, CrossEncoderReranker, HybridRetriever, select_mmr
from src.utils import get_path, load_config, read_jsonl, setup_logger, write_jsonl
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
    expected_parts = [part.strip().replace(".pdf", "") for part in expected_document.split(";") if part.strip()]
    hit_documents = set()
    for result in results:
        doc_name = result.get("metadata", {}).get("document_name", "")
        for expected in expected_parts:
            if expected and (expected in doc_name or doc_name in expected):
                hit_documents.add(expected)
    return bool(hit_documents)


def document_coverage(expected_document: str, results: List[Dict[str, Any]]) -> float:
    expected_parts = [part.strip().replace(".pdf", "") for part in expected_document.split(";") if part.strip()]
    if not expected_parts:
        return 0.0
    hit_documents = set()
    for result in results:
        doc_name = result.get("metadata", {}).get("document_name", "")
        for expected in expected_parts:
            if expected and (expected in doc_name or doc_name in expected):
                hit_documents.add(expected)
    return len(hit_documents) / len(expected_parts)


def flatten_child_chunks(chunks_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks = []
    for doc_data in chunks_data:
        chunks.extend(doc_data.get("child_chunks", []))
    return chunks


def attach_embeddings(results: List[Dict[str, Any]], chunk_embedding_map: Dict[str, List[float]]) -> List[Dict[str, Any]]:
    attached = []
    for result in results:
        item = dict(result)
        item["embedding"] = chunk_embedding_map.get(item.get("id"))
        attached.append(item)
    return attached


def strip_embedding(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    stripped = []
    for result in results:
        item = dict(result)
        item.pop("embedding", None)
        stripped.append(item)
    return stripped


def format_retrieved(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    formatted = []
    for index, result in enumerate(results, 1):
        formatted.append({
            "rank": index,
            "id": result.get("id"),
            "document_name": result.get("metadata", {}).get("document_name"),
            "parent_id": result.get("metadata", {}).get("parent_id"),
            "score": result.get("score"),
            "semantic_distance": result.get("semantic_distance"),
            "bm25_score": result.get("bm25_score"),
            "rrf_score": result.get("rrf_score"),
            "reranker_score": result.get("reranker_score"),
            "mmr_score": result.get("mmr_score"),
            "context_expanded": result.get("context_expanded", False),
            "text_preview": result.get("text", "")[:280],
        })
    return formatted


def evaluate_item(item: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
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
        "document_coverage": document_coverage(expected_document, results),
        "keyword_hit_rate": keyword_hit_rate(keywords, retrieved_texts),
        "keywords": keywords,
        "retrieved": format_retrieved(results),
    }


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    rates = [item["keyword_hit_rate"] for item in results]
    doc_hits = [item["document_hit"] for item in results]
    coverages = [item["document_coverage"] for item in results]
    by_difficulty = {}
    for item in results:
        difficulty = item.get("difficulty", "unknown")
        by_difficulty.setdefault(difficulty, []).append(item)
    return {
        "sample_count": len(results),
        "document_hit_rate": sum(doc_hits) / len(doc_hits) if doc_hits else 0,
        "document_coverage_avg": statistics.mean(coverages) if coverages else 0,
        "keyword_hit_rate_avg": statistics.mean(rates) if rates else 0,
        "keyword_hit_rate_median": statistics.median(rates) if rates else 0,
        "by_difficulty": {
            difficulty: {
                "count": len(items),
                "document_hit_rate": sum(item["document_hit"] for item in items) / len(items),
                "document_coverage_avg": statistics.mean(item["document_coverage"] for item in items),
                "keyword_hit_rate_avg": statistics.mean(item["keyword_hit_rate"] for item in items),
            }
            for difficulty, items in by_difficulty.items()
        },
    }


def build_stage_results(
    test_items: List[Dict[str, Any]],
    stage_name: str,
    retrieve_func,
) -> List[Dict[str, Any]]:
    stage_results = []
    for item in test_items:
        results = retrieve_func(item["question"])
        stage_results.append(evaluate_item(item, strip_embedding(results)))
    return stage_results


def compare_to_baseline(stage_results: List[Dict[str, Any]], baseline_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baseline_map = {item["id"]: item for item in baseline_results}
    comparisons = []
    for item in stage_results:
        baseline = baseline_map[item["id"]]
        comparisons.append({
            "id": item["id"],
            "difficulty": item.get("difficulty"),
            "type": item.get("type"),
            "question": item["question"],
            "baseline_document_hit": baseline["document_hit"],
            "stage_document_hit": item["document_hit"],
            "baseline_document_coverage": baseline["document_coverage"],
            "stage_document_coverage": item["document_coverage"],
            "baseline_keyword_hit_rate": baseline["keyword_hit_rate"],
            "stage_keyword_hit_rate": item["keyword_hit_rate"],
            "delta_keyword_hit_rate": item["keyword_hit_rate"] - baseline["keyword_hit_rate"],
            "baseline_retrieved": baseline["retrieved"],
            "stage_retrieved": item["retrieved"],
        })
    return comparisons


def write_stage_report(stage_name: str, summary: Dict[str, Any], comparisons: List[Dict[str, Any]], output_file: Path):
    improved = [item for item in comparisons if item["delta_keyword_hit_rate"] > 0.05]
    regressed = [item for item in comparisons if item["delta_keyword_hit_rate"] < -0.05]
    lines = [
        f"# {stage_name} retrieval-only 对比报告",
        "",
        "- 对比基线：stage_0_v2_baseline",
        "- 评估方式：只评估检索层，不调用 DeepSeek，不运行 RAGAS",
        "",
        "## 一、总体结果",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 文档命中率 | {summary['document_hit_rate']:.2%} |",
        f"| 多文档覆盖均值 | {summary['document_coverage_avg']:.2%} |",
        f"| 关键词命中均值 | {summary['keyword_hit_rate_avg']:.2%} |",
        f"| 关键词命中中位数 | {summary['keyword_hit_rate_median']:.2%} |",
        "",
        "## 二、相对基线变化",
        "",
        f"- 明显改善样本：{len(improved)}",
        f"- 明显退化样本：{len(regressed)}",
        "",
        "## 三、按难度统计",
        "",
        "| 难度 | 文档命中率 | 多文档覆盖均值 | 关键词命中均值 |",
        "|---|---:|---:|---:|",
    ]
    for difficulty in ["easy", "medium", "hard"]:
        if difficulty in summary["by_difficulty"]:
            row = summary["by_difficulty"][difficulty]
            lines.append(
                f"| {difficulty} | {row['document_hit_rate']:.2%} | {row['document_coverage_avg']:.2%} | {row['keyword_hit_rate_avg']:.2%} |"
            )

    lines.extend([
        "",
        "## 四、改善样本 Top 10",
        "",
        "| ID | 难度 | 问题 | 基线 | 当前 | 差值 |",
        "|---|---|---|---:|---:|---:|",
    ])
    for item in sorted(improved, key=lambda row: row["delta_keyword_hit_rate"], reverse=True)[:10]:
        question = item["question"].replace("|", " ")[:42]
        lines.append(
            f"| {item['id']} | {item['difficulty']} | {question} | {item['baseline_keyword_hit_rate']:.2%} | "
            f"{item['stage_keyword_hit_rate']:.2%} | {item['delta_keyword_hit_rate']:.2%} |"
        )

    lines.extend([
        "",
        "## 五、退化样本 Top 10",
        "",
        "| ID | 难度 | 问题 | 基线 | 当前 | 差值 |",
        "|---|---|---|---:|---:|---:|",
    ])
    for item in sorted(regressed, key=lambda row: row["delta_keyword_hit_rate"])[:10]:
        question = item["question"].replace("|", " ")[:42]
        lines.append(
            f"| {item['id']} | {item['difficulty']} | {question} | {item['baseline_keyword_hit_rate']:.2%} | "
            f"{item['stage_keyword_hit_rate']:.2%} | {item['delta_keyword_hit_rate']:.2%} |"
        )
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_comparison_report(stage_summaries: Dict[str, Dict[str, Any]], output_file: Path):
    lines = [
        "# v3 Retrieval 分阶段对比报告",
        "",
        "- 目标：逐阶段评估检索优化收益，避免多个变量混在一起无法归因",
        "- 分块：沿用 v2 semantic merge chunks，不重新分块",
        "- 模型：沿用 BGE-large-zh-v1.5；reranker 仅在配置启用且有模型路径时使用",
        "- 评估：retrieval-only，不调用 DeepSeek，不运行 RAGAS",
        "",
        "## 一、阶段定义",
        "",
        "| 阶段 | 策略 |",
        "|---|---|",
        "| stage_0_v2_baseline | v2 原始 BGE top-3 |",
        "| stage_1_semantic_candidate | BGE 扩大候选后截取 top-3 |",
        "| stage_2_bm25 | BM25 关键词检索 top-3 |",
        "| stage_3_hybrid_rrf | BGE + BM25 + RRF 融合排序 |",
        "| stage_4_hybrid_reranker | RRF 候选进入 CrossEncoder reranker 精排 |",
        "| stage_5_reranker_mmr | 在reranker或RRF候选上执行MMR去冗余 |",
        "| stage_6_context_expansion | 在最终候选上扩展 sibling 上下文 |",
        "",
        "## 二、总体指标",
        "",
        "| 阶段 | 文档命中率 | 多文档覆盖均值 | 关键词命中均值 | 关键词命中中位数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage_name, summary in stage_summaries.items():
        lines.append(
            f"| {stage_name} | {summary['document_hit_rate']:.2%} | {summary['document_coverage_avg']:.2%} | "
            f"{summary['keyword_hit_rate_avg']:.2%} | {summary['keyword_hit_rate_median']:.2%} |"
        )

    baseline = stage_summaries["stage_0_v2_baseline"]
    lines.extend([
        "",
        "## 三、相对 v2 baseline 变化",
        "",
        "| 阶段 | 文档命中率变化 | 多文档覆盖变化 | 关键词命中均值变化 |",
        "|---|---:|---:|---:|",
    ])
    for stage_name, summary in stage_summaries.items():
        lines.append(
            f"| {stage_name} | {summary['document_hit_rate'] - baseline['document_hit_rate']:+.2%} | "
            f"{summary['document_coverage_avg'] - baseline['document_coverage_avg']:+.2%} | "
            f"{summary['keyword_hit_rate_avg'] - baseline['keyword_hit_rate_avg']:+.2%} |"
        )

    best_keyword_stage = max(stage_summaries.items(), key=lambda item: item[1]["keyword_hit_rate_avg"])[0]
    best_coverage_stage = max(stage_summaries.items(), key=lambda item: item[1]["document_coverage_avg"])[0]
    lines.extend([
        "",
        "## 四、架构判断",
        "",
        f"- 关键词命中均值最佳阶段：`{best_keyword_stage}`。",
        f"- 多文档覆盖均值最佳阶段：`{best_coverage_stage}`。",
        "- 如果 stage_3 明显优于 stage_0，说明 Hybrid + RRF 值得进入生成评估。",
        "- 如果 stage_4 未启用 reranker，说明当前未配置本地 reranker 模型，不应把该阶段视为失败。",
        "- 如果 stage_5 指标提升，说明 MMR 去冗余对最终 top-k 有帮助。",
        "- 如果 stage_6 指标提升，说明后续完整 RAGAS 应使用扩展上下文，而不是只传 child chunk。",
    ])
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="V3 retrieval-only 分阶段评估与 Stage 6 参数消融")
    parser.add_argument("--ablation", action="store_true", help="运行 Stage 6 参数消融，不覆盖正式分阶段产物")
    parser.add_argument("--output-root", type=Path, help="自定义输出目录，默认使用正式输出目录下的 ablations")
    parser.add_argument("--report-root", type=Path, help="自定义报告目录，默认使用正式报告目录下的 ablations")
    return parser.parse_args()


def resolve_cli_path(path: Path) -> Path:
    return path if path.is_absolute() else project_root / path


def ablation_name(sibling_window: int, max_context_chars: int, mmr_lambda: float) -> str:
    return f"sw{sibling_window}_chars{max_context_chars}_mmr{int(round(mmr_lambda * 100)):03d}"


def ablation_score(summary: Dict[str, Any]) -> float:
    return 0.6 * summary["document_coverage_avg"] + 0.4 * summary["keyword_hit_rate_avg"]


def write_ablation_report(
    rows: List[Dict[str, Any]],
    current_name: str,
    output_file: Path,
):
    ranked = sorted(
        rows,
        key=lambda row: (
            row["selection_score"],
            row["summary"]["keyword_hit_rate_avg"],
            -row["parameters"]["max_context_chars"],
        ),
        reverse=True,
    )
    best = ranked[0]
    current = next((row for row in rows if row["name"] == current_name), None)
    compact_candidates = [
        row for row in ranked
        if row["parameters"]["max_context_chars"] == 1600
        and row["summary"]["document_coverage_avg"] >= best["summary"]["document_coverage_avg"] - 0.01
        and row["summary"]["keyword_hit_rate_avg"] >= best["summary"]["keyword_hit_rate_avg"] - 0.01
    ]
    compact = compact_candidates[0] if compact_candidates else None

    lines = [
        "# V3 Stage 6 Retrieval-Only 参数消融报告",
        "",
        "- 消融范围：`sibling_window ∈ {0,1}`、`max_context_chars ∈ {1600,2200}`、`mmr_lambda ∈ {0.65,0.70,0.75}`。",
        "- 评估范围：仅检索层，不调用 DeepSeek，不运行 RAGAS。",
        "- 选择分数：`0.6 × 多文档覆盖均值 + 0.4 × 关键词命中均值`。",
        "- 所有结果写入独立消融目录，不覆盖 v3 正式产物。",
        "",
        "## 一、消融结果",
        "",
        "| 排名 | 组合 | sibling_window | max_context_chars | mmr_lambda | 文档命中率 | 多文档覆盖 | 关键词命中 | 中位数 | 选择分数 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(ranked, 1):
        summary = row["summary"]
        parameters = row["parameters"]
        lines.append(
            f"| {rank} | `{row['name']}` | {parameters['sibling_window']} | {parameters['max_context_chars']} | "
            f"{parameters['mmr_lambda']:.2f} | {summary['document_hit_rate']:.2%} | "
            f"{summary['document_coverage_avg']:.2%} | {summary['keyword_hit_rate_avg']:.2%} | "
            f"{summary['keyword_hit_rate_median']:.2%} | {row['selection_score']:.4f} |"
        )

    lines.extend([
        "",
        "## 二、候选建议",
        "",
        f"- Retrieval-only 最优组合：`{best['name']}`。",
    ])
    if current:
        score_delta = best["selection_score"] - current["selection_score"]
        lines.append(f"- 相对当前正式组合 `{current_name}`，选择分数变化：`{score_delta:+.4f}`。")
    if compact:
        lines.append(f"- 等效短上下文候选：`{compact['name']}`，适合优先验证 faithfulness 与上下文噪声。")
    else:
        lines.append("- 未找到与最优组合覆盖率、关键词命中均在 1 个百分点内的 1600 字符候选。")
    lines.extend([
        "- Retrieval-only 指标不能直接判断 faithfulness；完整 RAGAS 只应验证一个候选组合。",
        "- 多文档五材料问题仍受 `final_top_k=3` 的结构性限制，本轮参数消融不能替代 document-level quota 或 sub-question retrieval。",
    ])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    logger = setup_logger()
    config = load_config("configs/v3_retrieval_optimized_config.yaml")
    retrieval_config = config["retrieval"]
    reranker_config = config["reranker"]
    context_config = config["context_expansion"]

    test_items = read_jsonl(get_path(config, "test_dataset"))
    chunks_data = read_jsonl(get_path(config, "processed_chunks") / "chunks.jsonl")
    child_chunks = flatten_child_chunks(chunks_data)
    logger.info(f"测试集: {len(test_items)}，v2 child chunks: {len(child_chunks)}")

    embedding_config = config["embedding"]
    embedder = BGEEmbedder(
        model_name=embedding_config["model_name"],
        device=embedding_config["device"],
        batch_size=embedding_config["batch_size"],
    )
    store = ChromaStore(
        persist_directory=str(get_path(config, "chroma_db")),
        collection_name=config["vectorstore"]["collection_name"],
        distance_metric=config["vectorstore"]["distance_metric"],
    )
    semantic_retriever = Retriever(
        vectorstore=store,
        embedder=embedder,
        top_k=retrieval_config["baseline_top_k"],
        score_threshold=retrieval_config["score_threshold"],
    )
    bm25_retriever = BM25Retriever(child_chunks)
    hybrid_retriever = HybridRetriever(semantic_retriever, bm25_retriever, rrf_k=retrieval_config["rrf_k"])
    context_expander = ContextExpander(chunks_data)

    chunk_embedding_map = {}
    for chunk in child_chunks:
        chunk_embedding_map[chunk["chunk_id"]] = None

    reranker = None
    if reranker_config.get("enabled") and reranker_config.get("model_name"):
        reranker = CrossEncoderReranker(
            model_name=reranker_config["model_name"],
            device=reranker_config["device"],
            batch_size=reranker_config["batch_size"],
        )
    elif reranker_config.get("enabled"):
        logger.warning("reranker已启用但未配置model_name，stage_4将回退为stage_3结果")

    stage_retrievers = {
        "stage_0_v2_baseline": lambda query: semantic_retriever.retrieve(query, top_k=retrieval_config["baseline_top_k"]),
        "stage_1_semantic_candidate": lambda query: semantic_retriever.retrieve(query, top_k=retrieval_config["semantic_candidate_k"])[:retrieval_config["final_top_k"]],
        "stage_2_bm25": lambda query: bm25_retriever.search(query, top_k=retrieval_config["final_top_k"]),
        "stage_3_hybrid_rrf": lambda query: hybrid_retriever.hybrid_search(
            query,
            semantic_top_k=retrieval_config["semantic_candidate_k"],
            bm25_top_k=retrieval_config["bm25_candidate_k"],
            fused_top_k=retrieval_config["rrf_candidate_k"],
        )[:retrieval_config["final_top_k"]],
    }

    reranker_cache = {}

    def get_reranked_candidates(query: str) -> List[Dict[str, Any]]:
        if query in reranker_cache:
            return reranker_cache[query]
        candidates = hybrid_retriever.hybrid_search(
            query,
            semantic_top_k=retrieval_config["semantic_candidate_k"],
            bm25_top_k=retrieval_config["bm25_candidate_k"],
            fused_top_k=reranker_config["input_top_k"],
        )
        if reranker:
            candidates = reranker.rerank(query, candidates, top_k=reranker_config["input_top_k"])
        reranker_cache[query] = candidates
        return candidates

    def stage_4(query: str) -> List[Dict[str, Any]]:
        return get_reranked_candidates(query)[:retrieval_config["final_top_k"]]

    mmr_input_cache: Dict[str, Tuple[List[Dict[str, Any]], List[float]]] = {}

    def get_mmr_inputs(query: str) -> Tuple[List[Dict[str, Any]], List[float]]:
        if query in mmr_input_cache:
            return mmr_input_cache[query]
        candidates = get_reranked_candidates(query)
        query_embedding = embedder.embed_query(query)
        candidate_texts = [item.get("text", "") for item in candidates]
        candidate_embeddings = embedder.embed_documents(candidate_texts) if candidate_texts else []
        enriched_candidates = []
        for item, embedding in zip(candidates, candidate_embeddings):
            enriched = dict(item)
            enriched["embedding"] = embedding
            enriched_candidates.append(enriched)
        mmr_input_cache[query] = (enriched_candidates, query_embedding)
        return mmr_input_cache[query]

    def stage_5(query: str, mmr_lambda: float = None) -> List[Dict[str, Any]]:
        enriched_candidates, query_embedding = get_mmr_inputs(query)
        return select_mmr(
            enriched_candidates,
            query_embedding=query_embedding,
            top_k=retrieval_config["final_top_k"],
            lambda_mult=retrieval_config["mmr_lambda"] if mmr_lambda is None else mmr_lambda,
        )

    def stage_6(
        query: str,
        sibling_window: int = None,
        max_context_chars: int = None,
        mmr_lambda: float = None,
    ) -> List[Dict[str, Any]]:
        base_results = stage_5(query, mmr_lambda=mmr_lambda)
        return context_expander.expand_results(
            base_results,
            sibling_window=context_config["sibling_window"] if sibling_window is None else sibling_window,
            max_context_chars=context_config["max_context_chars"] if max_context_chars is None else max_context_chars,
        )

    stage_retrievers["stage_4_hybrid_reranker"] = stage_4
    stage_retrievers["stage_5_reranker_mmr"] = stage_5
    stage_retrievers["stage_6_context_expansion"] = stage_6

    if args.ablation:
        output_root = resolve_cli_path(args.output_root) if args.output_root else get_path(config, "outputs") / "ablations"
        report_root = resolve_cli_path(args.report_root) if args.report_root else get_path(config, "reports") / "ablations"
        output_root.mkdir(parents=True, exist_ok=True)
        report_root.mkdir(parents=True, exist_ok=True)

        logger.info("预计算 baseline 与 reranker/MMR 输入，供全部消融组合复用")
        baseline_results = build_stage_results(
            test_items,
            "stage_0_v2_baseline",
            stage_retrievers["stage_0_v2_baseline"],
        )
        for item in test_items:
            get_mmr_inputs(item["question"])

        ablation_rows = []
        for sibling_window in [0, 1]:
            for max_context_chars in [1600, 2200]:
                for mmr_lambda in [0.65, 0.70, 0.75]:
                    name = ablation_name(sibling_window, max_context_chars, mmr_lambda)
                    logger.info(f"开始消融组合 {name}")
                    retrieve_func: Callable[[str], List[Dict[str, Any]]] = lambda query, sw=sibling_window, chars=max_context_chars, mmr=mmr_lambda: stage_6(
                        query,
                        sibling_window=sw,
                        max_context_chars=chars,
                        mmr_lambda=mmr,
                    )
                    stage_results = build_stage_results(test_items, name, retrieve_func)
                    summary = summarize(stage_results)
                    comparisons = compare_to_baseline(stage_results, baseline_results)
                    parameters = {
                        "sibling_window": sibling_window,
                        "max_context_chars": max_context_chars,
                        "mmr_lambda": mmr_lambda,
                    }
                    result = {
                        "name": name,
                        "parameters": parameters,
                        "selection_score": ablation_score(summary),
                        "summary": summary,
                    }
                    ablation_rows.append(result)

                    combination_output_dir = output_root / name
                    combination_report_dir = report_root / name
                    combination_output_dir.mkdir(parents=True, exist_ok=True)
                    combination_report_dir.mkdir(parents=True, exist_ok=True)
                    write_jsonl(stage_results, combination_output_dir / "retrieval_results.jsonl", pretty=True)
                    write_jsonl(comparisons, combination_output_dir / "compare_to_stage_0.jsonl", pretty=True)
                    (combination_output_dir / "summary.json").write_text(
                        json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    write_stage_report(name, summary, comparisons, combination_report_dir / "retrieval_report.md")
                    logger.info(f"消融组合 {name} 完成")

        current_name = ablation_name(
            context_config["sibling_window"],
            context_config["max_context_chars"],
            retrieval_config["mmr_lambda"],
        )
        ranked_rows = sorted(ablation_rows, key=lambda row: row["selection_score"], reverse=True)
        (output_root / "ablation_summary.json").write_text(
            json.dumps(ranked_rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        write_ablation_report(
            ablation_rows,
            current_name=current_name,
            output_file=report_root / "stage6_ablation_report.md",
        )
        logger.info(f"Stage 6 参数消融完成: {report_root / 'stage6_ablation_report.md'}")
        return

    output_root = get_path(config, "outputs")
    report_root = get_path(config, "reports")
    output_root.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)

    all_stage_results = {}
    stage_summaries = {}
    baseline_results = None
    for stage_name in config["stage_evaluation"]["stages"]:
        logger.info(f"开始评估 {stage_name}")
        stage_results = build_stage_results(test_items, stage_name, stage_retrievers[stage_name])
        all_stage_results[stage_name] = stage_results
        if stage_name == "stage_0_v2_baseline":
            baseline_results = stage_results
        summary = summarize(stage_results)
        stage_summaries[stage_name] = summary

        stage_output_dir = output_root / stage_name
        stage_report_dir = report_root / stage_name
        stage_output_dir.mkdir(parents=True, exist_ok=True)
        stage_report_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(stage_results, stage_output_dir / "retrieval_results.jsonl", pretty=True)
        (stage_output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        comparisons = compare_to_baseline(stage_results, baseline_results)
        write_jsonl(comparisons, stage_output_dir / "compare_to_stage_0.jsonl", pretty=True)
        write_stage_report(stage_name, summary, comparisons, stage_report_dir / "retrieval_report.md")
        logger.info(f"{stage_name} 完成")

    (output_root / "stage_summaries.json").write_text(json.dumps(stage_summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    write_comparison_report(stage_summaries, report_root / "v3_stage_comparison_report.md")
    logger.info(f"v3 retrieval-only分阶段评估完成: {report_root / 'v3_stage_comparison_report.md'}")


if __name__ == "__main__":
    main()
