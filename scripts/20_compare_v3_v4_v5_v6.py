"""生成 V3-V6 Query 优化对比与路由分组报告"""
from __future__ import annotations

import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_path, load_config, read_jsonl, setup_logger

METRICS = ["context_recall", "faithfulness", "answer_relevancy", "context_precision"]
FOCUS_IDS = {"test_005", "test_010", "test_021", "test_045", "test_046"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_maps(report):
    return {item["index"]: item.get("scores", {}) for item in report["sample_scores"]}


def average(scores):
    values = [float(scores[m]) for m in METRICS if isinstance(scores.get(m), (int, float))]
    return sum(values) / len(values) if values else 0.0


def write_report(test_items, reports, results, output_file):
    labels = ["v3", "v4", "v5-A", "v5-B", "v6"]
    lines = [
        "# V3-V6 Query 优化统一对比",
        "",
        "## 一、总体指标",
        "",
        "| 版本 | 平均分 | recall | faithfulness | relevancy | precision | Badcase |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in labels:
        report = reports[label]
        lines.append(
            f"| {label} | {report['summary']['average_score']:.4f} | "
            f"{report['scores']['context_recall']:.4f} | {report['scores']['faithfulness']:.4f} | "
            f"{report['scores']['answer_relevancy']:.4f} | {report['scores']['context_precision']:.4f} | "
            f"{report['summary']['badcase_count']} |"
        )

    maps = {label: score_maps(report) for label, report in reports.items()}
    grouped = {}
    for index, result in enumerate(results["v6"]):
        route = result["route"]
        grouped.setdefault(route, []).append(index)

    lines.extend([
        "",
        "## 二、V6 路由分组",
        "",
        "| 路由 | 样本数 | v4组内均分 | v5-A组内均分 | v6组内均分 | v6-v4 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for route in ["keyword", "original", "standalone"]:
        indexes = grouped.get(route, [])
        values = {}
        for label in ["v4", "v5-A", "v6"]:
            values[label] = sum(average(maps[label][i]) for i in indexes) / len(indexes)
        lines.append(
            f"| {route} | {len(indexes)} | {values['v4']:.4f} | "
            f"{values['v5-A']:.4f} | {values['v6']:.4f} | {values['v6'] - values['v4']:+.4f} |"
        )

    lines.extend([
        "",
        "## 三、重点样本",
        "",
        "| 样本 | 路由 | v3 | v4 | v5-A | v5-B | v6 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for index, item in enumerate(test_items):
        if item["id"] not in FOCUS_IDS:
            continue
        values = {label: average(maps[label][index]) for label in labels}
        lines.append(
            f"| {item['id']} | {results['v6'][index]['route']} | {values['v3']:.4f} | "
            f"{values['v4']:.4f} | {values['v5-A']:.4f} | {values['v5-B']:.4f} | {values['v6']:.4f} |"
        )

    lines.extend([
        "",
        "## 四、结论",
        "",
        "- v6 高于 v3，但低于 v4 和 v5-A，不作为新的总体最佳版本。",
        "- 路由架构本身可保留，因为它能显式避免所有问题统一关键词化；但当前规则只依据表面 marker，不能稳定预测哪种 Query 会获得更好的上下文。",
        "- v4 继续作为当前总体最佳实验版本，v6 作为独立路由实验保留，不覆盖旧版本。",
        "- 下一步应先做 retrieval-only 路由离线选择：对每题同时计算 original/keyword 的检索覆盖，再用可观测检索信号选择，而不是继续增加人工关键词规则。",
    ])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    logger = setup_logger()
    configs = {
        "v3": load_config("configs/v3_retrieval_optimized_config.yaml"),
        "v4": load_config("configs/v4_query_rewrite_config.yaml"),
        "v5": load_config("configs/v5_multi_query_config.yaml"),
        "v6": load_config("configs/v6_query_routing_config.yaml"),
    }
    roots = {key: get_path(value, "outputs") for key, value in configs.items()}
    reports = {
        "v3": load_json(roots["v3"] / "v3_stage6_evaluation_report.json"),
        "v4": load_json(roots["v4"] / "v4_query_rewrite_evaluation_report.json"),
        "v5-A": load_json(roots["v5"] / "v5_standalone_evaluation_report.json"),
        "v5-B": load_json(roots["v5"] / "v5_multi_query_fusion_evaluation_report.json"),
        "v6": load_json(roots["v6"] / "v6_query_routing_evaluation_report.json"),
    }
    results = {
        "v6": read_jsonl(roots["v6"] / "v6_query_routing_rag_results.jsonl"),
    }
    test_items = read_jsonl(get_path(configs["v6"], "test_dataset"))
    if [item["question"] for item in test_items] != [item["question"] for item in results["v6"]]:
        raise ValueError("v6 结果与测试集不一致")
    write_report(
        test_items,
        reports,
        results,
        get_path(configs["v6"], "reports") / "v3_v4_v5_v6_query_comparison_report.md",
    )
    logger.info("V3-V6 Query 对比报告已生成")


if __name__ == "__main__":
    main()
