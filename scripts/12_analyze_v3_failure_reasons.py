"""分析v3检索优化完整RAGAS结果的收益与退化原因"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_path, load_config, read_jsonl, setup_logger


METRIC_NAMES = ["context_recall", "faithfulness", "answer_relevancy", "context_precision"]


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_score(scores: Dict[str, Any], metric: str):
    value = scores.get(metric)
    return float(value) if isinstance(value, (int, float)) else None


def safe_score(scores: Dict[str, Any], metric: str) -> float:
    value = metric_score(scores, metric)
    return value if value is not None else 0.0


def sample_score_map(report: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {
        item["index"]: item.get("scores", {})
        for item in report.get("sample_scores", [])
    }


def badcase_index_set(badcases: List[Dict[str, Any]]) -> Set[int]:
    return {item["index"] for item in badcases if "index" in item}


def question_map(rag_results: List[Dict[str, Any]]) -> Dict[int, str]:
    return {index: item.get("question", "") for index, item in enumerate(rag_results)}


def validate_question_alignment(
    test_items: List[Dict[str, Any]],
    v2_rag_results: List[Dict[str, Any]],
    v3_rag_results: List[Dict[str, Any]],
):
    expected_questions = [item["question"] for item in test_items]
    for label, rag_results in [("v2", v2_rag_results), ("v3", v3_rag_results)]:
        actual_questions = [item.get("question", "") for item in rag_results]
        if actual_questions != expected_questions:
            raise ValueError(f"{label} RAG结果与当前测试集问题顺序不一致，拒绝按 index 生成分析报告")


def sample_id_map(test_items: List[Dict[str, Any]]) -> Dict[int, str]:
    return {index: item["id"] for index, item in enumerate(test_items)}


def summarize_metric_deltas(v2_scores: Dict[int, Dict[str, Any]], v3_scores: Dict[int, Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    summaries = {}
    all_indexes = sorted(set(v2_scores) | set(v3_scores))
    for metric in METRIC_NAMES:
        deltas = []
        for index in all_indexes:
            v2_value = metric_score(v2_scores.get(index, {}), metric)
            v3_value = metric_score(v3_scores.get(index, {}), metric)
            if v2_value is None or v3_value is None:
                continue
            deltas.append(v3_value - v2_value)
        improved = [delta for delta in deltas if delta > 0.05]
        regressed = [delta for delta in deltas if delta < -0.05]
        summaries[metric] = {
            "avg_delta": statistics.mean(deltas) if deltas else 0.0,
            "valid_count": len(deltas),
            "improved_count": len(improved),
            "regressed_count": len(regressed),
            "max_gain": max(deltas) if deltas else 0.0,
            "max_loss": min(deltas) if deltas else 0.0,
        }
    return summaries


def classify_root_causes(
    badcase: Dict[str, Any],
    v2_scores: Dict[int, Dict[str, Any]],
    v3_scores: Dict[int, Dict[str, Any]],
    retrieval_map: Dict[str, Dict[str, Any]],
    sample_ids: Dict[int, str],
) -> List[str]:
    index = badcase["index"]
    scores = v3_scores.get(index, {})
    causes = []

    recall_score = metric_score(scores, "context_recall")
    precision_score = metric_score(scores, "context_precision")
    faithfulness_score = metric_score(scores, "faithfulness")
    relevancy_score = metric_score(scores, "answer_relevancy")

    if recall_score is not None and recall_score < 0.5:
        causes.append("召回仍不完整")
    if precision_score is not None and precision_score < 0.5:
        causes.append("上下文噪声偏高")
    if faithfulness_score is not None and faithfulness_score < 0.5:
        causes.append("生成忠实度不足")
    if relevancy_score is not None and relevancy_score < 0.5:
        causes.append("答案相关性不足")

    v2_item = v2_scores.get(index, {})
    v2_recall_score = metric_score(v2_item, "context_recall")
    v2_faithfulness_score = metric_score(v2_item, "faithfulness")
    if recall_score is not None and v2_recall_score is not None and recall_score > v2_recall_score + 0.05:
        causes.append("较v2召回改善但未完全覆盖标准答案")
    if faithfulness_score is not None and v2_faithfulness_score is not None and faithfulness_score < v2_faithfulness_score - 0.05:
        causes.append("较v2忠实度下降")

    retrieval_item = retrieval_map.get(sample_ids.get(index, ""))
    if retrieval_item and retrieval_item.get("delta_keyword_hit_rate", 0.0) < -0.05:
        causes.append("retrieval-only关键词退化")
    if retrieval_item and retrieval_item.get("stage_document_coverage", 0.0) < 1.0:
        causes.append("多文档覆盖不足")

    return causes or ["RAGAS低分但未命中特定规则"]


def group_badcases_by_type(badcases: List[Dict[str, Any]]) -> Counter:
    counter = Counter()
    for badcase in badcases:
        for error_type in badcase.get("error_types", []):
            counter[error_type] += 1
    return counter


def top_sample_deltas(
    v2_scores: Dict[int, Dict[str, Any]],
    v3_scores: Dict[int, Dict[str, Any]],
    questions: Dict[int, str],
    sample_ids: Dict[int, str],
    metric: str,
    reverse: bool,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    rows = []
    for index in sorted(set(v2_scores) | set(v3_scores)):
        v2_value = metric_score(v2_scores.get(index, {}), metric)
        v3_value = metric_score(v3_scores.get(index, {}), metric)
        if v2_value is None or v3_value is None:
            continue
        delta = v3_value - v2_value
        if (reverse and delta <= 0) or (not reverse and delta >= 0):
            continue
        rows.append({
            "index": index,
            "id": sample_ids.get(index, f"index_{index}"),
            "question": questions.get(index, ""),
            "v2": v2_value,
            "v3": v3_value,
            "delta": delta,
        })
    return sorted(rows, key=lambda item: item["delta"], reverse=reverse)[:limit]


def write_report(
    v2_report: Dict[str, Any],
    v3_report: Dict[str, Any],
    v2_badcases: List[Dict[str, Any]],
    v3_badcases: List[Dict[str, Any]],
    v3_rag_results: List[Dict[str, Any]],
    stage6_compare: List[Dict[str, Any]],
    test_items: List[Dict[str, Any]],
    output_file: Path,
):
    v2_sample_scores = sample_score_map(v2_report)
    v3_sample_scores = sample_score_map(v3_report)
    questions = question_map(v3_rag_results)
    sample_ids = sample_id_map(test_items)
    metric_deltas = summarize_metric_deltas(v2_sample_scores, v3_sample_scores)

    v2_badcase_indexes = badcase_index_set(v2_badcases)
    v3_badcase_indexes = badcase_index_set(v3_badcases)
    resolved_indexes = sorted(v2_badcase_indexes - v3_badcase_indexes)
    new_indexes = sorted(v3_badcase_indexes - v2_badcase_indexes)
    persisted_indexes = sorted(v2_badcase_indexes & v3_badcase_indexes)
    retrieval_map = {item["id"]: item for item in stage6_compare}

    cause_counter = Counter()
    badcase_causes = []
    for badcase in v3_badcases:
        causes = classify_root_causes(badcase, v2_sample_scores, v3_sample_scores, retrieval_map, sample_ids)
        cause_counter.update(causes)
        badcase_causes.append({"badcase": badcase, "causes": causes})

    lines = [
        "# v3 检索优化效果原因分析报告",
        "",
        "## 一、核心结论",
        "",
        f"- v3 平均分从 `{v2_report['summary']['average_score']:.4f}` 提升到 `{v3_report['summary']['average_score']:.4f}`，提升 `{v3_report['summary']['average_score'] - v2_report['summary']['average_score']:+.4f}`。",
        f"- Badcase 从 `{v2_report['summary']['badcase_count']}` 个下降到 `{v3_report['summary']['badcase_count']}` 个，减少 `{v2_report['summary']['badcase_count'] - v3_report['summary']['badcase_count']}` 个。",
        "- 主要收益来自 `context_recall` 和 `context_precision` 同时提升，说明 Stage 6 检索链路确实把更多有效上下文送进生成阶段。",
        "- 主要代价是 `faithfulness` 小幅下降，说明 sibling context expansion 在提高覆盖的同时，也带入了一部分相邻噪声。",
        "",
        "## 二、总体指标变化",
        "",
        "| 指标 | v2 | v3 | 变化 | 架构含义 |",
        "|---|---:|---:|---:|---|",
    ]

    metric_meanings = {
        "context_recall": "标准答案覆盖能力明显增强",
        "context_precision": "送入生成的上下文更集中",
        "answer_relevancy": "答案更贴近问题意图",
        "faithfulness": "小幅下降，需控制扩展上下文噪声",
    }
    for metric in METRIC_NAMES:
        v2_score = v2_report["scores"].get(metric, 0.0)
        v3_score = v3_report["scores"].get(metric, 0.0)
        lines.append(f"| {metric} | {v2_score:.4f} | {v3_score:.4f} | {v3_score - v2_score:+.4f} | {metric_meanings[metric]} |")

    lines.extend([
        "",
        "## 三、逐样本变化统计",
        "",
        "| 指标 | 有效样本数 | 平均变化 | 改善样本数 | 退化样本数 | 最大提升 | 最大下降 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for metric, summary in metric_deltas.items():
        lines.append(
            f"| {metric} | {summary['valid_count']} | {summary['avg_delta']:+.4f} | {summary['improved_count']} | {summary['regressed_count']} | "
            f"{summary['max_gain']:+.4f} | {summary['max_loss']:+.4f} |"
        )

    lines.extend([
        "",
        "## 四、Badcase迁移情况",
        "",
        f"- v2中存在、v3已解决：{len(resolved_indexes)} 个",
        f"- v2和v3都存在：{len(persisted_indexes)} 个",
        f"- v3新增badcase：{len(new_indexes)} 个",
        "",
        "| 类别 | 样本ID |",
        "|---|---|",
        f"| 已解决 | {', '.join(sample_ids.get(index, f'index_{index}') for index in resolved_indexes) or '无'} |",
        f"| 持续存在 | {', '.join(sample_ids.get(index, f'index_{index}') for index in persisted_indexes) or '无'} |",
        f"| 新增 | {', '.join(sample_ids.get(index, f'index_{index}') for index in new_indexes) or '无'} |",
        "",
        "## 五、v3 Badcase错误类型",
        "",
        "| RAGAS错误类型 | 数量 | 解释 |",
        "|---|---:|---|",
    ])

    error_explanations = {
        "retrieval_recall_low": "标准答案关键事实没有被完整覆盖，仍是当前主因",
        "retrieval_precision_low": "上下文中有噪声或排序位置不够理想",
        "hallucination_or_unfaithful": "生成答案与上下文支撑不完全一致",
        "answer_not_relevant": "答案没有充分回应问题意图",
        "generation_error": "生成阶段调用失败",
        "retrieval_missing": "没有检索到上下文",
        "no_answer": "模型拒答或未给出有效答案",
    }
    for error_type, count in group_badcases_by_type(v3_badcases).most_common():
        lines.append(f"| {error_type} | {count} | {error_explanations.get(error_type, '需要人工复核')} |")

    lines.extend([
        "",
        "## 六、规则归因结果",
        "",
        "| 归因 | 样本数 | 处理建议 |",
        "|---|---:|---|",
    ])
    cause_suggestions = {
        "召回仍不完整": "继续优化 hard 问题的多跳召回，优先检查 query rewrite 或分问题检索",
        "上下文噪声偏高": "收紧 sibling_window 或 max_context_chars，并检查 RRF候选是否偏离主题",
        "生成忠实度不足": "加强 prompt 中只基于上下文回答、数字缺失时明确说明的约束",
        "答案相关性不足": "对分析型问题增加回答结构约束，避免只回答局部事实",
        "较v2召回改善但未完全覆盖标准答案": "说明方向正确，但仍需补充多文档/多指标覆盖",
        "较v2忠实度下降": "重点检查扩展上下文是否带入相邻但非答案证据",
        "retrieval-only关键词退化": "回看 Stage 6 对应样本，必要时提高 RRF中BM25召回权重或保留关键词强匹配片段",
        "多文档覆盖不足": "针对跨公司/跨报告问题增加按文档去重和文档级配额",
        "RAGAS低分但未命中特定规则": "进入人工复核，判断是否为RAGAS误判或标准答案粒度过细",
    }
    for cause, count in cause_counter.most_common():
        lines.append(f"| {cause} | {count} | {cause_suggestions.get(cause, '人工复核')} |")

    lines.extend([
        "",
        "## 七、提升最明显样本",
        "",
        "### context_recall 提升 Top 8",
        "",
        "| 样本 | 问题 | v2 | v3 | 变化 |",
        "|---|---|---:|---:|---:|",
    ])
    for row in top_sample_deltas(v2_sample_scores, v3_sample_scores, questions, sample_ids, "context_recall", True):
        lines.append(f"| {row['id']} | {row['question'][:42].replace('|', ' ')} | {row['v2']:.4f} | {row['v3']:.4f} | {row['delta']:+.4f} |")

    lines.extend([
        "",
        "### context_precision 提升 Top 8",
        "",
        "| 样本 | 问题 | v2 | v3 | 变化 |",
        "|---|---|---:|---:|---:|",
    ])
    for row in top_sample_deltas(v2_sample_scores, v3_sample_scores, questions, sample_ids, "context_precision", True):
        lines.append(f"| {row['id']} | {row['question'][:42].replace('|', ' ')} | {row['v2']:.4f} | {row['v3']:.4f} | {row['delta']:+.4f} |")

    lines.extend([
        "",
        "## 八、退化重点样本",
        "",
        "### faithfulness 下降 Top 8",
        "",
        "| 样本 | 问题 | v2 | v3 | 变化 |",
        "|---|---|---:|---:|---:|",
    ])
    for row in top_sample_deltas(v2_sample_scores, v3_sample_scores, questions, sample_ids, "faithfulness", False):
        lines.append(f"| {row['id']} | {row['question'][:42].replace('|', ' ')} | {row['v2']:.4f} | {row['v3']:.4f} | {row['delta']:+.4f} |")

    lines.extend([
        "",
        "### answer_relevancy 下降 Top 8",
        "",
        "| 样本 | 问题 | v2 | v3 | 变化 |",
        "|---|---|---:|---:|---:|",
    ])
    for row in top_sample_deltas(v2_sample_scores, v3_sample_scores, questions, sample_ids, "answer_relevancy", False):
        lines.append(f"| {row['id']} | {row['question'][:42].replace('|', ' ')} | {row['v2']:.4f} | {row['v3']:.4f} | {row['delta']:+.4f} |")

    lines.extend([
        "",
        "## 九、v3仍失败样本明细",
        "",
        "| 样本 | 错误类型 | 归因 | 问题 |",
        "|---|---|---|---|",
    ])
    for item in badcase_causes:
        badcase = item["badcase"]
        sample_id = sample_ids.get(badcase["index"], f"index_{badcase['index']}")
        errors = ", ".join(badcase.get("error_types", []))
        causes = ", ".join(item["causes"])
        question = badcase.get("question", "")[:52].replace("|", " ")
        lines.append(f"| {sample_id} | {errors} | {causes} | {question} |")

    lines.extend([
        "",
        "## 十、下一步建议",
        "",
        "1. 保留 Stage 6 作为 v3 主方案，因为完整RAGAS平均分和badcase数量均显著优于v2。",
        "2. 对 `faithfulness` 下降样本做上下文人工复核，重点检查 sibling context 是否把相邻但非答案片段送入生成。",
        f"3. 针对 `retrieval_recall_low` 的 {group_badcases_by_type(v3_badcases).get('retrieval_recall_low', 0)} 个样本，优先做 query rewrite 或按问题拆分的多路检索，而不是继续无约束扩大 top-k。",
        "4. 针对跨文档问题，增加文档级配额或按 document_name 去重，避免 top-3 被同一文档占满。",
        "5. 在生成 prompt 中增加金融数值题约束：如果上下文缺少某个指标，必须说明缺失，不要用相邻指标替代。",
        "6. 轻量参数消融已完成，候选 `sibling_window=1`、`max_context_chars=1600`、`mmr_lambda=0.65` 未超过正式 v3；下一步转向 document-level quota、boilerplate 过滤和 sub-question retrieval。",
    ])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    logger = setup_logger()
    v2_config = load_config("configs/v2_semantic_merge_config.yaml")
    v3_config = load_config("configs/v3_retrieval_optimized_config.yaml")

    v2_outputs = get_path(v2_config, "outputs")
    v3_outputs = get_path(v3_config, "outputs")
    v3_reports = get_path(v3_config, "reports")
    test_items = read_jsonl(get_path(v3_config, "test_dataset"))
    v2_rag_results = read_jsonl(v2_outputs / "evaluation_rag_results.jsonl")
    v3_rag_results = read_jsonl(v3_outputs / "v3_stage6_rag_results.jsonl")
    validate_question_alignment(test_items, v2_rag_results, v3_rag_results)

    write_report(
        v2_report=load_json(v2_outputs / "evaluation_report.json"),
        v3_report=load_json(v3_outputs / "v3_stage6_evaluation_report.json"),
        v2_badcases=read_jsonl(v2_outputs / "badcases.jsonl"),
        v3_badcases=read_jsonl(v3_outputs / "v3_stage6_badcases.jsonl"),
        v3_rag_results=v3_rag_results,
        stage6_compare=read_jsonl(v3_outputs / "stage_6_context_expansion" / "compare_to_stage_0.jsonl"),
        test_items=test_items,
        output_file=v3_reports / "v3_failure_reason_analysis.md",
    )
    logger.info(f"v3原因分析报告已生成: {v3_reports / 'v3_failure_reason_analysis.md'}")


if __name__ == "__main__":
    main()
