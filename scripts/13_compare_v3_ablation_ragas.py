"""比较 v3 正式参数与参数消融候选的完整 RAGAS 结果"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_path, load_config, read_jsonl


METRIC_NAMES = ["context_recall", "faithfulness", "answer_relevancy", "context_precision"]


def parse_args():
    parser = argparse.ArgumentParser(description="比较 v3 正式结果与参数消融候选")
    parser.add_argument("--candidate-run-name", required=True, help="候选完整评估的 run_name")
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def score_map(report: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {item["index"]: item.get("scores", {}) for item in report.get("sample_scores", [])}


def metric_value(scores: Dict[str, Any], metric: str):
    value = scores.get(metric)
    return float(value) if isinstance(value, (int, float)) else None


def validate_alignment(test_items: List[Dict[str, Any]], baseline_results: List[Dict[str, Any]], candidate_results: List[Dict[str, Any]]):
    expected = [item["question"] for item in test_items]
    for label, results in [("baseline", baseline_results), ("candidate", candidate_results)]:
        questions = [item.get("question", "") for item in results]
        if questions != expected:
            raise ValueError(f"{label} RAG结果与当前测试集问题顺序不一致")


def write_report(
    baseline_report: Dict[str, Any],
    candidate_report: Dict[str, Any],
    test_items: List[Dict[str, Any]],
    candidate_run_name: str,
    output_file: Path,
):
    baseline_scores = score_map(baseline_report)
    candidate_scores = score_map(candidate_report)
    focus_ids = {"test_033", "test_047", "test_049"}

    lines = [
        "# v3 正式参数与消融候选完整 RAGAS 对比",
        "",
        f"- 正式基线：`v3_stage6`",
        f"- 候选：`{candidate_run_name}`",
        "",
        "## 一、总体指标",
        "",
        "| 指标 | 正式 v3 | 候选 | 变化 |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRIC_NAMES:
        baseline_value = baseline_report["scores"][metric]
        candidate_value = candidate_report["scores"][metric]
        lines.append(f"| {metric} | {baseline_value:.4f} | {candidate_value:.4f} | {candidate_value - baseline_value:+.4f} |")

    baseline_average = baseline_report["summary"]["average_score"]
    candidate_average = candidate_report["summary"]["average_score"]
    lines.extend([
        f"| 平均分 | {baseline_average:.4f} | {candidate_average:.4f} | {candidate_average - baseline_average:+.4f} |",
        "",
        "## 二、Badcase",
        "",
        f"- 正式 v3：`{baseline_report['summary']['badcase_count']}` 个。",
        f"- 候选：`{candidate_report['summary']['badcase_count']}` 个。",
        f"- 变化：`{candidate_report['summary']['badcase_count'] - baseline_report['summary']['badcase_count']:+d}` 个。",
        "",
        "## 三、重点样本",
        "",
        "| 样本 | 指标 | 正式 v3 | 候选 | 变化 |",
        "|---|---|---:|---:|---:|",
    ])
    for index, item in enumerate(test_items):
        if item["id"] not in focus_ids:
            continue
        for metric in METRIC_NAMES:
            baseline_value = metric_value(baseline_scores.get(index, {}), metric)
            candidate_value = metric_value(candidate_scores.get(index, {}), metric)
            if baseline_value is None or candidate_value is None:
                continue
            lines.append(
                f"| {item['id']} | {metric} | {baseline_value:.4f} | {candidate_value:.4f} | "
                f"{candidate_value - baseline_value:+.4f} |"
            )

    lines.extend([
        "",
        "## 四、判断",
        "",
    ])
    if candidate_average > baseline_average and candidate_report["summary"]["badcase_count"] <= baseline_report["summary"]["badcase_count"]:
        lines.append("- 候选平均分提升且 badcase 未增加，可以进入 v3 参数更新评审。")
    elif candidate_average > baseline_average:
        lines.append("- 候选平均分提升但 badcase 增加，需要逐例复核后再决定是否替换正式参数。")
    else:
        lines.append("- 候选未超过正式 v3，保留现有正式参数；参数微调收益不足，下一步转向结构性检索优化。")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    config = load_config("configs/v3_retrieval_optimized_config.yaml")
    outputs_dir = get_path(config, "outputs")
    reports_dir = get_path(config, "reports")
    test_items = read_jsonl(get_path(config, "test_dataset"))
    baseline_results = read_jsonl(outputs_dir / "v3_stage6_rag_results.jsonl")
    candidate_results = read_jsonl(outputs_dir / f"{args.candidate_run_name}_rag_results.jsonl")
    validate_alignment(test_items, baseline_results, candidate_results)
    write_report(
        baseline_report=load_json(outputs_dir / "v3_stage6_evaluation_report.json"),
        candidate_report=load_json(outputs_dir / f"{args.candidate_run_name}_evaluation_report.json"),
        test_items=test_items,
        candidate_run_name=args.candidate_run_name,
        output_file=reports_dir / f"{args.candidate_run_name}_comparison_report.md",
    )


if __name__ == "__main__":
    main()
