"""生成 v2 RAGAS 报告、v1/v2 对比报告和 badcase 对比报告"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


def read_json(path: str):
    return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))


def read_jsonl(path: str):
    file_path = PROJECT_ROOT / path
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    decoder = json.JSONDecoder()
    position = 0
    items = []
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            break
        item, position = decoder.raw_decode(text, position)
        items.append(item)
    return items


def write_text(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_text(src: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text((PROJECT_ROOT / src).read_text(encoding="utf-8"), encoding="utf-8")


def main():
    reports_v2 = PROJECT_ROOT / "reports" / "v2_semantic_merge"
    reports_cmp = PROJECT_ROOT / "reports" / "comparison"
    reports_v2.mkdir(parents=True, exist_ok=True)
    reports_cmp.mkdir(parents=True, exist_ok=True)

    v1 = read_json("outputs/evaluation_report.json")
    v2 = read_json("outputs_v2_semantic_merge/evaluation_report.json")
    retrieval = read_json("reports/v2_semantic_merge/retrieval_only/retrieval_summary.json")
    chunking = read_json("reports/v2_semantic_merge/chunking_summary_0.85.json")
    v1_badcases = read_jsonl("outputs/badcases.jsonl")
    v2_badcases = read_jsonl("outputs_v2_semantic_merge/badcases.jsonl")

    copy_text("outputs_v2_semantic_merge/evaluation_report.json", reports_v2 / "ragas_evaluation_report.json")
    copy_text("outputs_v2_semantic_merge/badcases.jsonl", reports_v2 / "badcases.jsonl")
    copy_text("outputs_v2_semantic_merge/evaluation_rag_results.jsonl", reports_v2 / "evaluation_rag_results.jsonl")

    v1_summary = v1["summary"]
    v2_summary = v2["summary"]
    v1_scores = v1["scores"]
    v2_scores = v2["scores"]

    v2_report_lines = [
        "# v2 Semantic Merge RAGAS 评估报告",
        "",
        "- 版本：v2 semantic merge",
        "- 正式阈值：`0.85`",
        "- 测试集：`data/test_dataset.jsonl`，50 题",
        "- 向量库：`data/chroma_db_v2_semantic_merge/`，480 个向量",
        "- 生成模型：配置中的 `deepseek-chat`",
        "",
        "## 一、指标结果",
        "",
        "| 指标 | 得分 |",
        "|---|---:|",
        f"| average_score | {v2_summary['average_score']:.4f} |",
    ]
    for metric, value in v2_scores.items():
        v2_report_lines.append(f"| {metric} | {value:.4f} |")
    v2_report_lines.extend([
        "",
        "## 二、Badcase 统计",
        "",
        f"- Badcase 数量：{v2_summary['badcase_count']} / {v2_summary['total_samples']}",
        f"- Badcase 比例：{v2_summary['badcase_rate']:.2%}",
        "",
        "### 错误类型统计",
        "",
        "| 错误类型 | 数量 |",
        "|---|---:|",
    ])
    for error_type, count in v2.get("badcase_error_type_counts", {}).items():
        v2_report_lines.append(f"| {error_type} | {count} |")
    v2_report_lines.extend([
        "",
        "## 三、检索层预检查",
        "",
        f"- v2 文档命中率：{retrieval['v2']['document_hit_rate']:.2%}",
        f"- v2 关键词命中均值：{retrieval['v2']['keyword_hit_rate_avg']:.2%}",
        "- retrieval-only 明显改善：7 个样本；明显退化：8 个样本；基本持平：35 个样本。",
        "",
        "## 四、结论",
        "",
        "v2 在 RAGAS 总分、answer_relevancy、context_precision 和 faithfulness 上均高于 v1，context_recall 小幅提升。",
        "但 badcase 数量从 v1 的 28 增至 v2 的 30，说明分块融合提高了平均质量，但仍存在部分样本低于 badcase 阈值。",
    ])
    write_text(reports_v2 / "ragas_evaluation_report.md", v2_report_lines)

    comparison_rows = [("average_score", v1_summary["average_score"], v2_summary["average_score"])]
    for metric in ["context_recall", "faithfulness", "answer_relevancy", "context_precision"]:
        comparison_rows.append((metric, v1_scores[metric], v2_scores[metric]))

    comparison_lines = [
        "# v1 Baseline vs v2 Semantic Merge 对比报告",
        "",
        "- v1：原始 parent-child child chunks，598 个向量",
        "- v2：同一 parent 内相邻 child 语义融合，阈值 `0.85`，480 个向量",
        "- 控制变量：测试集、Embedding、Chroma、top_k、DeepSeek、RAGAS 指标保持一致",
        "",
        "## 一、分块对比",
        "",
        "| 项目 | v1 | v2 | 变化 |",
        "|---|---:|---:|---:|",
        f"| parent chunks | 198 | {chunking['total_parents']} | 0 |",
        f"| child chunks | 598 | {chunking['total_v2_children']} | -{598 - chunking['total_v2_children']} |",
        f"| child 减少比例 | 0.00% | {chunking['reduction_rate']:.2%} | +{chunking['reduction_rate']:.2%} |",
        f"| child token 中位数 | 约 300 | {chunking['tokens_median']} | 增大 |",
        f"| child token 最大值 | 约 300+ | {chunking['tokens_max']} | 受 600 限制 |",
        "",
        "## 二、Retrieval-Only 对比",
        "",
        "| 指标 | v1 | v2 | 变化 |",
        "|---|---:|---:|---:|",
        f"| 文档命中率 | {retrieval['v1']['document_hit_rate']:.2%} | {retrieval['v2']['document_hit_rate']:.2%} | {retrieval['v2']['document_hit_rate'] - retrieval['v1']['document_hit_rate']:+.2%} |",
        f"| 关键词命中均值 | {retrieval['v1']['keyword_hit_rate_avg']:.2%} | {retrieval['v2']['keyword_hit_rate_avg']:.2%} | {retrieval['v2']['keyword_hit_rate_avg'] - retrieval['v1']['keyword_hit_rate_avg']:+.2%} |",
        f"| 关键词命中中位数 | {retrieval['v1']['keyword_hit_rate_median']:.2%} | {retrieval['v2']['keyword_hit_rate_median']:.2%} | {retrieval['v2']['keyword_hit_rate_median'] - retrieval['v1']['keyword_hit_rate_median']:+.2%} |",
        "",
        "## 三、RAGAS 指标对比",
        "",
        "| 指标 | v1 | v2 | 变化 |",
        "|---|---:|---:|---:|",
    ]
    for metric, v1_value, v2_value in comparison_rows:
        comparison_lines.append(f"| {metric} | {v1_value:.4f} | {v2_value:.4f} | {v2_value - v1_value:+.4f} |")
    comparison_lines.extend([
        "",
        "## 四、Badcase 对比",
        "",
        "| 项目 | v1 | v2 | 变化 |",
        "|---|---:|---:|---:|",
        f"| Badcase 数量 | {v1_summary['badcase_count']} | {v2_summary['badcase_count']} | {v2_summary['badcase_count'] - v1_summary['badcase_count']:+d} |",
        f"| Badcase 比例 | {v1_summary['badcase_rate']:.2%} | {v2_summary['badcase_rate']:.2%} | {v2_summary['badcase_rate'] - v1_summary['badcase_rate']:+.2%} |",
        "",
        "### 错误类型变化",
        "",
        "| 错误类型 | v1 | v2 | 变化 |",
        "|---|---:|---:|---:|",
    ])
    all_error_types = sorted(set(v1.get("badcase_error_type_counts", {})) | set(v2.get("badcase_error_type_counts", {})))
    for error_type in all_error_types:
        v1_count = v1.get("badcase_error_type_counts", {}).get(error_type, 0)
        v2_count = v2.get("badcase_error_type_counts", {}).get(error_type, 0)
        comparison_lines.append(f"| {error_type} | {v1_count} | {v2_count} | {v2_count - v1_count:+d} |")
    comparison_lines.extend([
        "",
        "## 五、结论",
        "",
        "v2 semantic merge 的主要收益体现在 `answer_relevancy` 和 `context_precision`，说明语义融合后上下文更利于生成相关答案，且 RAGAS 判断的上下文精度明显提高。",
        "不过 badcase 数量从 28 增至 30，说明部分样本仍低于 0.5 阈值。这个结果不是单纯全面变好，而是平均指标改善、个别样本仍需跟踪。",
        "",
        "## 六、建议",
        "",
        "1. 保留 v2 semantic merge 作为有效优化方向。",
        "2. 下一步不要继续调低阈值，而应优先分析 v2 新增 badcase 和 retrieval-only 退化样本。",
        "3. v3 可考虑 child 检索后 parent 扩展、hybrid search 或 rerank，而不是继续单纯扩大 chunk。",
    ])
    write_text(reports_cmp / "v1_vs_v2_report.md", comparison_lines)

    v1_bad_ids = {item.get("index") for item in v1_badcases}
    v2_bad_ids = {item.get("index") for item in v2_badcases}
    common_bad = sorted(v1_bad_ids & v2_bad_ids)
    new_bad = sorted(v2_bad_ids - v1_bad_ids)
    resolved_bad = sorted(v1_bad_ids - v2_bad_ids)
    badcase_lines = [
        "# v1/v2 Badcase 对比分析",
        "",
        f"- v1 badcase：{len(v1_badcases)}",
        f"- v2 badcase：{len(v2_badcases)}",
        f"- 共同 badcase：{len(common_bad)}",
        f"- v2 新增 badcase：{len(new_bad)}",
        f"- v2 解决的 v1 badcase：{len(resolved_bad)}",
        "",
        "## 一、Badcase 集合变化",
        "",
        f"- 共同 badcase index：`{common_bad}`",
        f"- v2 新增 badcase index：`{new_bad}`",
        f"- v2 解决的 v1 badcase index：`{resolved_bad}`",
        "",
        "## 二、解释",
        "",
        "v2 平均指标提高，但 badcase 数略增，说明 RAGAS 阈值下的样本级稳定性还没有同步改善。",
        "这类情况在 chunk 变大后比较常见：上下文更完整，平均相关性提升，但某些细粒度指标题可能被更宽的语义块稀释。",
    ]
    write_text(reports_cmp / "badcase_delta.md", badcase_lines)

    print(json.dumps({
        "v1_average": v1_summary["average_score"],
        "v2_average": v2_summary["average_score"],
        "v1_badcases": v1_summary["badcase_count"],
        "v2_badcases": v2_summary["badcase_count"],
        "reports": [
            str(reports_v2 / "ragas_evaluation_report.md"),
            str(reports_cmp / "v1_vs_v2_report.md"),
            str(reports_cmp / "badcase_delta.md"),
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
