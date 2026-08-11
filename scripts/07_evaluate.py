"""
Phase 5: RAGAS评估与Badcase分析
对RAG系统进行完整评估
"""
import argparse
import sys
import json
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, get_path, setup_logger, read_jsonl, write_jsonl
from src.embedding import BGEEmbedder
from src.vectorstore import ChromaStore
from src.rag import Retriever, DeepSeekGenerator, RAGPipeline
from src.evaluation import RAGASEvaluator


def parse_args():
    parser = argparse.ArgumentParser(description="RAGAS评估与Badcase分析")
    parser.add_argument("--config", default="configs/baseline_config.yaml", help="评估配置文件")
    parser.add_argument("--evaluation-only", action="store_true", help="复用已有 evaluation_rag_results.jsonl，仅运行 RAGAS")
    return parser.parse_args()


def load_test_dataset(test_file: Path) -> dict:
    """加载测试数据集"""
    test_items = read_jsonl(test_file)

    questions = [item['question'] for item in test_items]
    ground_truths = [item['ground_truth'] for item in test_items]
    metadata = [item.get('metadata', {}) for item in test_items]

    return {
        'questions': questions,
        'ground_truths': ground_truths,
        'metadata': metadata
    }


def main():
    """主函数"""
    # 初始化日志
    logger = setup_logger()
    args = parse_args()
    logger.info("=" * 60)
    logger.info("Phase 5: RAGAS评估与Badcase分析")
    logger.info("=" * 60)

    # 加载配置
    config = load_config(args.config)
    logger.info("配置文件加载成功")

    # 加载测试集
    test_dataset_path = Path(config['paths']['test_dataset'])
    logger.info(f"加载测试集: {test_dataset_path}")

    test_data = load_test_dataset(test_dataset_path)
    logger.info(f"测试集大小: {len(test_data['questions'])} 题")

    outputs_dir = get_path(config, 'outputs')
    rag_results_jsonl_file = outputs_dir / "evaluation_rag_results.jsonl"
    if args.evaluation_only:
        rag_results = read_jsonl(rag_results_jsonl_file)
        if [item.get('question') for item in rag_results] != test_data['questions']:
            raise ValueError(f"已有RAG结果与当前测试集不匹配: {rag_results_jsonl_file}")
        logger.info(f"复用已有RAG结果: {len(rag_results)} 个问题")
    else:
        logger.info("\n初始化RAG Pipeline...")
        embedding_config = config['embedding']
        embedder = BGEEmbedder(
            model_name=embedding_config['model_name'],
            device=embedding_config['device'],
            batch_size=embedding_config['batch_size']
        )
        vectorstore_config = config['vectorstore']
        chroma_db_path = get_path(config, 'chroma_db')
        store = ChromaStore(
            persist_directory=str(chroma_db_path),
            collection_name=vectorstore_config['collection_name'],
            distance_metric=vectorstore_config['distance_metric']
        )
        retrieval_config = config['retrieval']
        retriever = Retriever(
            vectorstore=store,
            embedder=embedder,
            top_k=retrieval_config['top_k'],
            score_threshold=retrieval_config['score_threshold']
        )
        generation_config = config['generation']
        generator = DeepSeekGenerator(
            model=generation_config['model'],
            temperature=generation_config['temperature'],
            max_tokens=generation_config['max_tokens']
        )
        rag = RAGPipeline(retriever=retriever, generator=generator)
        logger.info("RAG Pipeline初始化完成")
        rag_results = rag.batch_query(
            questions=test_data['questions'],
            return_contexts=True
        )
        logger.info(f"RAG查询完成: {len(rag_results)} 个问题")
        rag_results_file = outputs_dir / "evaluation_rag_results.json"
        with open(rag_results_file, 'w', encoding='utf-8') as f:
            json.dump(rag_results, f, ensure_ascii=False, indent=2)
        write_jsonl(rag_results, rag_results_jsonl_file, pretty=True)
        logger.info(f"RAG结果已保存: {rag_results_file}")
        logger.info(f"RAG结果JSONL已保存: {rag_results_jsonl_file}")

    # 初始化RAGAS评估器
    logger.info("\n=" * 60)
    logger.info("开始RAGAS评估...")
    logger.info("=" * 60)

    evaluator = RAGASEvaluator()

    # 执行评估
    evaluation_result = evaluator.evaluate_from_results(
        rag_results=rag_results,
        ground_truths=test_data['ground_truths']
    )

    # 打印评估结果
    logger.info("\n" + "=" * 60)
    logger.info("评估结果")
    logger.info("=" * 60)
    logger.info(f"平均分: {evaluation_result['average_score']:.4f}")
    logger.info("\n各项指标:")
    for metric, score in evaluation_result['scores'].items():
        logger.info(f"  {metric}: {score:.4f}")

    # 检查是否达到目标
    target_scores = config['evaluation']['target_scores']
    logger.info("\n目标达成情况:")
    logger.info(f"  平均分: {evaluation_result['average_score']:.4f} "
               f"(目标: {target_scores['average']})")

    for metric, target in target_scores.items():
        if metric in evaluation_result['scores']:
            actual = evaluation_result['scores'][metric]
            status = "✓" if actual >= target else "✗"
            logger.info(f"  {metric}: {actual:.4f} (目标: {target}) {status}")

    # Badcase分析
    logger.info("\n=" * 60)
    logger.info("Badcase分析")
    logger.info("=" * 60)

    badcases = evaluator.analyze_badcases(
        rag_results=rag_results,
        ground_truths=test_data['ground_truths'],
        sample_scores=evaluation_result.get('sample_scores', []),
        threshold=0.5
    )
    error_type_counts = evaluator.count_error_types(badcases)

    logger.info(f"发现 {len(badcases)} 个badcase")
    for error_type, count in error_type_counts.items():
        logger.info(f"  {error_type}: {count}")

    badcases_jsonl_file = outputs_dir / "badcases.jsonl"
    write_jsonl(badcases, badcases_jsonl_file, pretty=True)
    logger.info(f"Badcase JSONL已保存: {badcases_jsonl_file}")

    # 生成评估报告
    report_file = outputs_dir / "evaluation_report.json"
    evaluator.generate_report(
        evaluation_result=evaluation_result,
        badcases=badcases,
        output_file=report_file
    )

    # 生成可读的评估报告
    readable_report_file = outputs_dir / "evaluation_report.md"
    generate_readable_report(
        evaluation_result,
        badcases,
        test_data,
        target_scores,
        error_type_counts,
        readable_report_file
    )

    logger.info("=" * 60)
    logger.info("评估完成!")
    logger.info(f"评估报告: {report_file}")
    logger.info(f"可读报告: {readable_report_file}")
    logger.info("=" * 60)


def generate_readable_report(
    evaluation_result: dict,
    badcases: list,
    test_data: dict,
    target_scores: dict,
    error_type_counts: dict,
    output_file: Path
):
    """生成可读的Markdown评估报告"""

    report_lines = [
        "# 金融RAG系统评估报告",
        "",
        "**评估日期:** 2026-08-05",
        f"**测试集大小:** {evaluation_result['total_samples']} 题",
        "",
        "## 1. 评估结果总览",
        "",
        f"**平均分:** {evaluation_result['average_score']:.4f}",
        "",
        "### 各项指标得分",
        "",
        "| 指标 | 得分 | 目标 | 状态 |",
        "|------|------|------|------|"
    ]

    for metric, score in evaluation_result['scores'].items():
        target = target_scores.get(metric)
        if target is None:
            report_lines.append(f"| {metric} | {score:.4f} | 未设置 | - |")
        else:
            status = "✓ 达标" if score >= target else "✗ 未达标"
            report_lines.append(f"| {metric} | {score:.4f} | {target:.2f} | {status} |")

    report_lines.extend([
        "",
        "## 2. Badcase分析",
        "",
        f"**Badcase数量:** {len(badcases)}",
        f"**Badcase比例:** {len(badcases) / evaluation_result['total_samples'] * 100:.2f}%",
        ""
    ])

    if error_type_counts:
        report_lines.extend([
            "### 错误类型统计",
            "",
            "| 错误类型 | 数量 |",
            "|----------|------|"
        ])
        for error_type, count in error_type_counts.items():
            report_lines.append(f"| {error_type} | {count} |")
        report_lines.append("")

    if badcases:
        report_lines.append("### Badcase详情")
        report_lines.append("")

        for idx, badcase in enumerate(badcases[:10], 1):  # 只显示前10个
            report_lines.extend([
                f"#### Badcase {idx}",
                "",
                f"**问题:** {badcase['question']}",
                "",
                f"**生成答案:** {badcase['answer']}",
                "",
                f"**标准答案:** {badcase['ground_truth']}",
                "",
                f"**错误类型:** {', '.join(badcase.get('error_types', []))}",
                f"**检索文档数:** {badcase.get('retrieved_count', 0)}",
                f"**样本分数:** {badcase.get('scores', {})}",
                "",
                "---",
                ""
            ])

    report_lines.extend([
        "## 3. 总结与建议",
        "",
        "### 已达成目标",
        ""
    ])

    achieved = [
        metric for metric, score in evaluation_result['scores'].items()
        if metric in target_scores and score >= target_scores[metric]
    ]

    if achieved:
        for metric in achieved:
            report_lines.append(f"- {metric}: {evaluation_result['scores'][metric]:.4f}")
    else:
        report_lines.append("- 无")

    report_lines.extend([
        "",
        "### 待优化项",
        ""
    ])

    to_improve = [
        metric for metric, score in evaluation_result['scores'].items()
        if metric in target_scores and score < target_scores[metric]
    ]

    if to_improve:
        for metric in to_improve:
            gap = target_scores.get(metric, 0.0) - evaluation_result['scores'][metric]
            report_lines.append(f"- {metric}: 差距 {gap:.4f}")
    else:
        report_lines.append("- 所有指标均已达标")

    report_lines.extend([
        "",
        "### 优化建议",
        "",
        "1. **检索优化:** 在后续优化阶段评估top-k参数和Rerank方案",
        "2. **分块策略:** 对父子分块大小和重叠窗口做消融实验",
        "3. **多模态增强:** 检查图表和表格描述是否覆盖关键指标",
        "4. **Prompt优化:** 改进生成器的金融问答约束和引用格式",
        "5. **后续特性:** Semantic Merge、Hybrid Search、Query Rewrite按设计方案留待后续优化",
        ""
    ])

    # 写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))


if __name__ == "__main__":
    main()
