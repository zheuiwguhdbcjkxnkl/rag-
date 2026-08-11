"""生成 v3、v4、v5 统一效果对比报告"""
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


def sample_score_map(report):
    return {
        item["index"]: item.get("scores", {})
        for item in report.get("sample_scores", [])
    }


def sample_average(scores):
    values = [
        float(scores[metric])
        for metric in METRICS
        if isinstance(scores.get(metric), (int, float))
    ]
    return sum(values) / len(values) if values else None


def context_ids(item):
    return [context.get("id") for context in item.get("contexts", [])]


def validate_alignment(test_items, results_by_name):
    expected = [item["question"] for item in test_items]
    for name, results in results_by_name.items():
        if [item.get("question") for item in results] != expected:
            raise ValueError(f"{name} 结果与测试集不一致")


def write_report(test_items, reports, results, query_summary, output_file):
    labels = ["v3", "v4", "v5-A", "v5-B"]
    lines = [
        "# v3、v4、v5 Query 优化统一对比",
        "",
        "- v3：原始问题进入正式 Stage 6 检索链路。",
        "- v4：关键词化 Query 进入完整检索链路。",
        "- v5-A：完整 standalone Query 进入完整检索链路。",
        "- v5-B：原始/standalone 语义召回 + 原始/keyword BM25 + RRF 融合。",
        "",
        "## 一、总体指标",
        "",
        "| 版本 | 平均分 | context_recall | faithfulness | answer_relevancy | context_precision | Badcase |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in labels:
        report = reports[label]
        summary = report["summary"]
        scores = report["scores"]
        lines.append(
            f"| {label} | {summary['average_score']:.4f} | "
            f"{scores['context_recall']:.4f} | {scores['faithfulness']:.4f} | "
            f"{scores['answer_relevancy']:.4f} | {scores['context_precision']:.4f} | "
            f"{summary['badcase_count']} |"
        )

    lines.extend([
        "",
        "## 二、结构化改写质量",
        "",
        f"- 总样本：{query_summary['total']}。",
        f"- 改写成功：{query_summary['success_count']}。",
        f"- 语义校验通过：{query_summary['valid_count']}。",
        f"- standalone 实际变化：{query_summary['standalone_changed_count']}。",
        f"- keyword 实际变化：{query_summary['keyword_changed_count']}。",
        "- 多数测试问题原本已是完整问句，因此 standalone 保持原句是正确行为。",
        "",
        "## 三、检索上下文变化",
        "",
    ])
    base = results["v3"]
    for label in ["v4", "v5-A", "v5-B"]:
        changed = sum(
            context_ids(old) != context_ids(new)
            for old, new in zip(base, results[label])
        )
        lines.append(f"- {label} 相对 v3：{changed}/50 题上下文发生变化。")

    score_maps = {name: sample_score_map(report) for name, report in reports.items()}
    lines.extend([
        "",
        "## 四、重点样本",
        "",
        "| 样本 | v3 | v4 | v5-A | v5-B | 原问题 |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for index, item in enumerate(test_items):
        if item["id"] not in FOCUS_IDS:
            continue
        averages = {
            label: sample_average(score_maps[label].get(index, {}))
            for label in labels
        }
        lines.append(
            f"| {item['id']} | {averages['v3']:.4f} | {averages['v4']:.4f} | "
            f"{averages['v5-A']:.4f} | {averages['v5-B']:.4f} | {item['question']} |"
        )

    lines.extend([
        "",
        "## 五、结论",
        "",
        "- v4 仍是总体最佳：平均分最高、Badcase 最少，说明关键词化对当前测试集的检索收益真实存在。",
        "- v5-A 的 faithfulness、answer relevancy 和 context precision 表现最好或接近最好，但 recall 较低，说明完整语义有助于精确回答，却没有继承关键词化的召回收益。",
        "- v5-B 未达到预期。四路候选在统一 RRF 后再截断到 reranker top-10，增加了候选竞争；关键词高重合片段可能挤掉真正包含关系证据的片段，导致 precision 和 faithfulness 同时下降。",
        "- 不采用 v5-B，也不继续盲调 RRF 权重。下一步应采用按问题类型选择 Query 表示，而不是所有问题强制多路融合。",
        "- 推荐以 v4 为当前实验最佳版本，同时设计轻量路由：直接事实/指标问题使用 keyword Query；因果、分别、比较、传导和跨文档问题使用 original/standalone Query。",
    ])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    logger = setup_logger()
    v3_config = load_config("configs/v3_retrieval_optimized_config.yaml")
    v4_config = load_config("configs/v4_query_rewrite_config.yaml")
    v5_config = load_config("configs/v5_multi_query_config.yaml")
    v3_outputs = get_path(v3_config, "outputs")
    v4_outputs = get_path(v4_config, "outputs")
    v5_outputs = get_path(v5_config, "outputs")
    test_items = read_jsonl(get_path(v5_config, "test_dataset"))

    reports = {
        "v3": load_json(v3_outputs / "v3_stage6_evaluation_report.json"),
        "v4": load_json(v4_outputs / "v4_query_rewrite_evaluation_report.json"),
        "v5-A": load_json(v5_outputs / "v5_standalone_evaluation_report.json"),
        "v5-B": load_json(v5_outputs / "v5_multi_query_fusion_evaluation_report.json"),
    }
    results = {
        "v3": read_jsonl(v3_outputs / "v3_stage6_rag_results.jsonl"),
        "v4": read_jsonl(v4_outputs / "v4_query_rewrite_rag_results.jsonl"),
        "v5-A": read_jsonl(v5_outputs / "v5_standalone_rag_results.jsonl"),
        "v5-B": read_jsonl(v5_outputs / "v5_multi_query_fusion_rag_results.jsonl"),
    }
    validate_alignment(test_items, results)
    write_report(
        test_items,
        reports,
        results,
        load_json(v5_outputs / "v5_structured_queries_summary.json"),
        get_path(v5_config, "reports") / "v3_v4_v5_query_comparison_report.md",
    )
    logger.info("v3/v4/v5 统一对比报告已生成")


if __name__ == "__main__":
    main()
