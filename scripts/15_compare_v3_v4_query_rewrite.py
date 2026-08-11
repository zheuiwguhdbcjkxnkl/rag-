"""比较 v3 正式版与 v4 Query 改写版的完整 RAGAS 结果"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_path, load_config, read_jsonl, setup_logger


METRICS = [
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
]


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def score_map(report: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {
        item["index"]: item.get("scores", {})
        for item in report.get("sample_scores", [])
    }


def sample_average(scores: Dict[str, Any]) -> Optional[float]:
    values = [
        float(scores[metric])
        for metric in METRICS
        if isinstance(scores.get(metric), (int, float))
    ]
    return sum(values) / len(values) if values else None


def validate_alignment(
    test_items: List[Dict[str, Any]],
    v3_results: List[Dict[str, Any]],
    v4_results: List[Dict[str, Any]],
) -> None:
    expected = [item["question"] for item in test_items]
    for label, results in [("v3", v3_results), ("v4", v4_results)]:
        if [item.get("question") for item in results] != expected:
            raise ValueError(f"{label} RAG 结果与当前测试集问题顺序不一致")


def changed_context_count(
    v3_results: List[Dict[str, Any]],
    v4_results: List[Dict[str, Any]],
) -> int:
    count = 0
    for v3_item, v4_item in zip(v3_results, v4_results):
        v3_ids = [context.get("id") for context in v3_item.get("contexts", [])]
        v4_ids = [context.get("id") for context in v4_item.get("contexts", [])]
        if v3_ids != v4_ids:
            count += 1
    return count


def ranked_sample_changes(
    test_items: List[Dict[str, Any]],
    v3_results: List[Dict[str, Any]],
    v4_results: List[Dict[str, Any]],
    v3_report: Dict[str, Any],
    v4_report: Dict[str, Any],
) -> List[Dict[str, Any]]:
    v3_scores = score_map(v3_report)
    v4_scores = score_map(v4_report)
    changes = []
    for index, item in enumerate(test_items):
        v3_average = sample_average(v3_scores.get(index, {}))
        v4_average = sample_average(v4_scores.get(index, {}))
        if v3_average is None or v4_average is None:
            continue
        changes.append({
            "id": item["id"],
            "question": item["question"],
            "retrieval_query": v4_results[index].get("retrieval_query", ""),
            "v3_average": v3_average,
            "v4_average": v4_average,
            "delta": v4_average - v3_average,
            "rewrite_status": v4_results[index].get("rewrite_status", ""),
        })
    return sorted(changes, key=lambda item: item["delta"], reverse=True)


def append_change_table(
    lines: List[str],
    title: str,
    changes: List[Dict[str, Any]],
) -> None:
    lines.extend([
        f"### {title}",
        "",
        "| 样本 | v3均分 | v4均分 | 变化 | 原问题 | 改写Query |",
        "|---|---:|---:|---:|---|---|",
    ])
    if not changes:
        lines.append("| 无 | - | - | - | - | - |")
        return
    for item in changes:
        lines.append(
            f"| {item['id']} | {item['v3_average']:.4f} | "
            f"{item['v4_average']:.4f} | {item['delta']:+.4f} | "
            f"{item['question']} | {item['retrieval_query']} |"
        )


def write_report(
    test_items: List[Dict[str, Any]],
    v3_results: List[Dict[str, Any]],
    v4_results: List[Dict[str, Any]],
    v3_report: Dict[str, Any],
    v4_report: Dict[str, Any],
    v4_summary: Dict[str, Any],
    output_file: Path,
) -> None:
    v3_average = v3_report["summary"]["average_score"]
    v4_average = v4_report["summary"]["average_score"]
    v3_badcases = v3_report["summary"]["badcase_count"]
    v4_badcases = v4_report["summary"]["badcase_count"]
    changes = ranked_sample_changes(
        test_items,
        v3_results,
        v4_results,
        v3_report,
        v4_report,
    )
    improvements = [item for item in changes if item["delta"] > 0][:10]
    regressions = sorted(
        [item for item in changes if item["delta"] < 0],
        key=lambda item: item["delta"],
    )[:10]
    rewrite_stats = v4_summary["query_rewrite"]

    lines = [
        "# v3 与 v4 Query 改写完整 RAGAS 对比",
        "",
        "- v3：正式 Stage 6 检索链路。",
        "- v4：在相同链路前新增单轮 Query 改写；改写只用于检索。",
        "- 测试集、生成参数与 RAGAS 口径相同。",
        "",
        "## 一、总体指标",
        "",
        "| 指标 | v3 | v4 | 变化 |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        old = v3_report["scores"][metric]
        new = v4_report["scores"][metric]
        lines.append(f"| {metric} | {old:.4f} | {new:.4f} | {new - old:+.4f} |")
    lines.extend([
        f"| 平均分 | {v3_average:.4f} | {v4_average:.4f} | {v4_average - v3_average:+.4f} |",
        "",
        "## 二、Badcase 与改写统计",
        "",
        f"- v3 Badcase：{v3_badcases} 个。",
        f"- v4 Badcase：{v4_badcases} 个，变化 {v4_badcases - v3_badcases:+d} 个。",
        f"- 改写成功：{rewrite_stats['success_count']} 题。",
        f"- Query 发生变化：{rewrite_stats['changed_count']} 题。",
        f"- 回退原问题：{rewrite_stats['fallback_count']} 题。",
        f"- 检索上下文发生变化：{changed_context_count(v3_results, v4_results)} 题。",
        "",
        "## 三、逐样本变化",
        "",
    ])
    append_change_table(lines, "改善最大的样本", improvements)
    lines.append("")
    append_change_table(lines, "退化最大的样本", regressions)

    lines.extend([
        "",
        "## 四、架构结论",
        "",
    ])
    if v4_average > v3_average and v4_badcases <= v3_badcases:
        lines.append("- v4 平均分提升且 Badcase 未增加，Query 改写可以进入正式升级评审。")
    elif v4_average > v3_average:
        lines.append("- v4 平均分提升但 Badcase 增加，需要先复核退化样本，再决定是否替换 v3。")
    else:
        lines.append("- v4 平均分未超过 v3，不替换正式版本；应根据退化样本收紧改写规则或增加改写触发判断。")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    logger = setup_logger()
    v3_config = load_config("configs/v3_retrieval_optimized_config.yaml")
    v4_config = load_config("configs/v4_query_rewrite_config.yaml")
    v3_outputs = get_path(v3_config, "outputs")
    v4_outputs = get_path(v4_config, "outputs")
    v4_reports = get_path(v4_config, "reports")

    test_items = read_jsonl(get_path(v4_config, "test_dataset"))
    v3_results = read_jsonl(v3_outputs / "v3_stage6_rag_results.jsonl")
    v4_results = read_jsonl(v4_outputs / "v4_query_rewrite_rag_results.jsonl")
    validate_alignment(test_items, v3_results, v4_results)

    write_report(
        test_items=test_items,
        v3_results=v3_results,
        v4_results=v4_results,
        v3_report=load_json(v3_outputs / "v3_stage6_evaluation_report.json"),
        v4_report=load_json(v4_outputs / "v4_query_rewrite_evaluation_report.json"),
        v4_summary=load_json(v4_outputs / "v4_query_rewrite_run_summary.json"),
        output_file=v4_reports / "v3_vs_v4_query_rewrite_report.md",
    )
    logger.info("v3/v4 Query 改写对比报告已生成")


if __name__ == "__main__":
    main()
