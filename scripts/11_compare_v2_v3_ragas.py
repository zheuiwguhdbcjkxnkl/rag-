"""生成v2与v3完整RAGAS对比报告"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_path, load_config, setup_logger


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_delta(v3_scores: Dict[str, float], v2_scores: Dict[str, float], metric: str) -> float:
    return v3_scores.get(metric, 0.0) - v2_scores.get(metric, 0.0)


def generate_report(v2_report: Dict[str, Any], v3_report: Dict[str, Any], output_file: Path):
    v2_summary = v2_report["summary"]
    v3_summary = v3_report["summary"]
    v2_scores = v2_report["scores"]
    v3_scores = v3_report["scores"]
    metrics = sorted(set(v2_scores) | set(v3_scores))

    lines = [
        "# v2 vs v3 RAGAS 效果对比报告",
        "",
        "- v2：semantic merge chunks + BGE top-3",
        "- v3：沿用 v2 chunks，使用 Stage 6 检索优化链路",
        "- v3检索链路：`BGE + BM25 + RRF + bge-reranker-v2-m3 + MMR + sibling context expansion`",
        "- 目的：判断 retrieval-only 最优方案是否能传导到完整生成评估",
        "",
        "## 一、总览对比",
        "",
        "| 版本 | 平均分 | Badcase数 | Badcase比例 |",
        "|---|---:|---:|---:|",
        f"| v2 semantic merge | {v2_summary['average_score']:.4f} | {v2_summary['badcase_count']} | {v2_summary['badcase_rate']:.2%} |",
        f"| v3 retrieval optimized | {v3_summary['average_score']:.4f} | {v3_summary['badcase_count']} | {v3_summary['badcase_rate']:.2%} |",
        "",
        "## 二、指标变化",
        "",
        "| 指标 | v2 | v3 | 变化 |",
        "|---|---:|---:|---:|",
    ]

    for metric in metrics:
        lines.append(
            f"| {metric} | {v2_scores.get(metric, 0.0):.4f} | {v3_scores.get(metric, 0.0):.4f} | "
            f"{metric_delta(v3_scores, v2_scores, metric):+.4f} |"
        )

    average_delta = v3_summary["average_score"] - v2_summary["average_score"]
    badcase_delta = v3_summary["badcase_count"] - v2_summary["badcase_count"]
    lines.extend([
        "",
        "## 三、架构判断",
        "",
        f"- 平均分变化：{average_delta:+.4f}",
        f"- Badcase数量变化：{badcase_delta:+d}",
    ])

    if average_delta > 0 and badcase_delta <= 0:
        lines.append("- 结论：v3 检索优化可以作为正式升级方向，后续重点做参数收敛和退化样本复盘。")
    elif average_delta > 0:
        lines.append("- 结论：v3 总体指标提升，但 badcase 增加，需要先分析新增 badcase 再决定上线策略。")
    elif badcase_delta < 0:
        lines.append("- 结论：v3 降低了 badcase，但平均分未提升，需要检查 RAGAS 单项指标是否被上下文噪声影响。")
    else:
        lines.append("- 结论：v3 完整生成评估未优于 v2，不建议直接固化为最终版本，应回到 Stage 3/Stage 6 参数做消融。")

    lines.extend([
        "",
        "## 四、后续建议",
        "",
        "- 如果 `context_recall` 提升但 `context_precision` 下降，优先调小 `sibling_window` 或 `max_context_chars`。",
        "- 如果 `faithfulness` 下降，优先检查扩展上下文是否把相邻但非答案片段带入生成。",
        "- 如果 `answer_relevancy` 下降，优先优化生成 prompt，而不是继续扩大召回候选。",
        "- 固定跟踪 retrieval-only 已知退化样本 `test_033`、`test_014`。",
    ])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    logger = setup_logger()
    v2_config = load_config("configs/v2_semantic_merge_config.yaml")
    v3_config = load_config("configs/v3_retrieval_optimized_config.yaml")

    v2_report_path = get_path(v2_config, "outputs") / "evaluation_report.json"
    v3_report_path = get_path(v3_config, "outputs") / "v3_stage6_evaluation_report.json"
    output_file = project_root / "reports" / "comparison" / "v2_vs_v3_retrieval_optimized_report.md"

    if not v2_report_path.exists():
        raise FileNotFoundError(f"未找到v2评估报告: {v2_report_path}")
    if not v3_report_path.exists():
        raise FileNotFoundError(f"未找到v3评估报告: {v3_report_path}")

    generate_report(
        v2_report=load_json(v2_report_path),
        v3_report=load_json(v3_report_path),
        output_file=output_file,
    )
    logger.info(f"v2/v3对比报告已生成: {output_file}")


if __name__ == "__main__":
    main()
