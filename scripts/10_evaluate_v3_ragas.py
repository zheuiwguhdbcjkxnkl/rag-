"""V3 Stage 6: 完整RAGAS评估与Badcase分析"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation import RAGASEvaluator
from src.rag import DeepSeekGenerator, RAGPipeline, build_v3_retriever, v3_run_parameters
from src.utils import get_path, load_config, read_jsonl, setup_logger, write_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="V3 Stage 6 完整 RAGAS 评估")
    parser.add_argument("--run-name", default="v3_stage6", help="输出文件前缀；使用非默认值可隔离候选评估")
    parser.add_argument("--evaluation-only", action="store_true", help="复用已有 RAG 结果，仅重新运行 RAGAS")
    parser.add_argument("--sibling-window", type=int, help="覆盖配置中的 sibling_window")
    parser.add_argument("--max-context-chars", type=int, help="覆盖配置中的 max_context_chars")
    parser.add_argument("--mmr-lambda", type=float, help="覆盖配置中的 mmr_lambda")
    return parser.parse_args()


def load_test_dataset(test_file: Path) -> Dict[str, Any]:
    test_items = read_jsonl(test_file)
    return {
        "items": test_items,
        "questions": [item["question"] for item in test_items],
        "ground_truths": [item["ground_truth"] for item in test_items],
        "metadata": [item.get("metadata", {}) for item in test_items],
    }


def generate_readable_report(
    evaluation_result: Dict[str, Any],
    badcases: List[Dict[str, Any]],
    target_scores: Dict[str, float],
    error_type_counts: Dict[str, int],
    output_file: Path,
):
    lines = [
        "# v3 检索优化版 RAGAS 评估报告",
        "",
        "- 版本：v3 retrieval optimized",
        "- 正式候选：Stage 6 `BGE + BM25 + RRF + bge-reranker-v2-m3 + MMR + sibling context expansion`",
        "- 分块：沿用 v2 semantic merge chunks，不重新分块",
        "- 生成模型：沿用 DeepSeek `deepseek-chat`",
        "- Embedding：沿用 `BGE-large-zh-v1.5`",
        "",
        "## 一、评估结果总览",
        "",
        f"- 测试集大小：{evaluation_result['total_samples']} 题",
        f"- 平均分：{evaluation_result['average_score']:.4f}",
        f"- Badcase数量：{len(badcases)}",
        f"- Badcase比例：{len(badcases) / evaluation_result['total_samples']:.2%}",
        "",
        "| 指标 | 得分 | 目标 | 状态 |",
        "|---|---:|---:|---|",
    ]

    for metric, score in evaluation_result["scores"].items():
        target = target_scores.get(metric)
        if target is None:
            lines.append(f"| {metric} | {score:.4f} | 未设置 | - |")
        else:
            status = "达标" if score >= target else "未达标"
            lines.append(f"| {metric} | {score:.4f} | {target:.2f} | {status} |")

    lines.extend([
        "",
        "## 二、Badcase错误类型",
        "",
        "| 错误类型 | 数量 |",
        "|---|---:|",
    ])
    if error_type_counts:
        for error_type, count in error_type_counts.items():
            lines.append(f"| {error_type} | {count} |")
    else:
        lines.append("| 无 | 0 |")

    lines.extend([
        "",
        "## 三、Badcase样例",
        "",
    ])
    if badcases:
        for index, badcase in enumerate(badcases[:10], 1):
            lines.extend([
                f"### Badcase {index}",
                "",
                f"- 问题：{badcase['question']}",
                f"- 错误类型：{', '.join(badcase.get('error_types', []))}",
                f"- 样本分数：{badcase.get('scores', {})}",
                f"- 生成答案：{badcase['answer']}",
                f"- 标准答案：{badcase['ground_truth']}",
                "",
            ])
    else:
        lines.append("- 无")

    lines.extend([
        "",
        "## 四、架构判断",
        "",
        "- v3 正式评估使用 retrieval-only 阶段表现最好的 Stage 6，避免把未充分验证的检索策略直接用于生成。",
        "- 如果 RAGAS 的 `context_recall` 提升，说明 Stage 6 的召回和上下文扩展收益可以传导到生成链路。",
        "- 如果 `context_precision` 或 `faithfulness` 下降，说明 sibling context 扩展引入了噪声，后续需要收紧 `sibling_window` 或 `max_context_chars`。",
        "- 后续重点跟踪 retrieval-only 已知退化样本 `test_033` 和 `test_014`。",
    ])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_run_metadata(
    outputs_dir: Path,
    run_name: str,
    parameters: Dict[str, Any],
):
    metadata_file = outputs_dir / f"{run_name}_run_metadata.json"
    existing_artifacts = [
        outputs_dir / f"{run_name}_rag_results.jsonl",
        outputs_dir / f"{run_name}_rag_results.json",
        outputs_dir / f"{run_name}_badcases.jsonl",
        outputs_dir / f"{run_name}_evaluation_report.json",
    ]
    if metadata_file.exists():
        existing = json.loads(metadata_file.read_text(encoding="utf-8"))
        if existing != parameters:
            raise ValueError(
                f"run_name={run_name} 已绑定其他参数，请更换 run_name。已有参数: {existing}，当前参数: {parameters}"
            )
        return
    if any(path.exists() for path in existing_artifacts):
        raise ValueError(
            f"run_name={run_name} 已存在旧产物但缺少参数元数据，拒绝自动复用；请先迁移元数据或更换 run_name"
        )
    metadata_file.write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")


def run_rag_with_checkpoint(
    rag: RAGPipeline,
    questions: List[str],
    checkpoint_file: Path,
    logger,
    max_retries: int = 3,
) -> List[Dict[str, Any]]:
    results = []
    if checkpoint_file.exists():
        results = read_jsonl(checkpoint_file)
        checkpoint_questions = [item.get("question") for item in results]
        if checkpoint_questions != questions[:len(results)]:
            raise ValueError(f"断点文件与当前测试集不匹配: {checkpoint_file}")
        logger.info(f"检测到已有断点结果: {len(results)} 条")

    start_index = len(results)
    for index, question in enumerate(questions[start_index:], start=start_index + 1):
        logger.info(f"执行v3 RAG查询: {index}/{len(questions)}")
        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                result = rag.query(question, return_contexts=True)
                results.append(result)
                write_jsonl(results, checkpoint_file, pretty=True)
                break
            except Exception as exc:
                last_error = exc
                logger.warning(f"第{index}题第{attempt}次生成失败: {exc}")
                time.sleep(5 * attempt)
        else:
            logger.error(f"第{index}题生成失败，写入错误结果后继续")
            results.append({
                "question": question,
                "answer": "",
                "retrieved_count": 0,
                "usage": {},
                "model": getattr(rag.generator, "model", ""),
                "contexts": [],
                "error": str(last_error),
            })
            write_jsonl(results, checkpoint_file, pretty=True)
    return results


def main():
    args = parse_args()
    logger = setup_logger()
    logger.info("=" * 60)
    logger.info("V3 Stage 6: RAGAS评估与Badcase分析")
    logger.info("=" * 60)

    config = load_config("configs/v3_retrieval_optimized_config.yaml")
    if args.sibling_window is not None:
        config["context_expansion"]["sibling_window"] = args.sibling_window
    if args.max_context_chars is not None:
        config["context_expansion"]["max_context_chars"] = args.max_context_chars
    if args.mmr_lambda is not None:
        config["retrieval"]["mmr_lambda"] = args.mmr_lambda
    logger.info(
        "运行参数: run_name={}, sibling_window={}, max_context_chars={}, mmr_lambda={}",
        args.run_name,
        config["context_expansion"]["sibling_window"],
        config["context_expansion"]["max_context_chars"],
        config["retrieval"]["mmr_lambda"],
    )
    test_data = load_test_dataset(get_path(config, "test_dataset"))
    logger.info(f"测试集大小: {len(test_data['questions'])} 题")

    generation_config = config["generation"]
    rag = None
    if not args.evaluation_only:
        logger.info("初始化v3 Stage 6检索器...")
        retriever = build_v3_retriever(config)
        generator = DeepSeekGenerator(
            model=generation_config["model"],
            temperature=generation_config["temperature"],
            max_tokens=generation_config["max_tokens"],
        )
        rag = RAGPipeline(retriever=retriever, generator=generator)

    outputs_dir = get_path(config, "outputs")
    reports_dir = get_path(config, "reports")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    run_parameters = {
        "run_name": args.run_name,
        **v3_run_parameters(config),
    }
    ensure_run_metadata(outputs_dir, args.run_name, run_parameters)

    logger.info("开始执行v3 RAG查询...")
    checkpoint_file = outputs_dir / f"{args.run_name}_rag_results.jsonl"
    if args.evaluation_only:
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"evaluation-only 缺少 RAG 结果: {checkpoint_file}")
        rag_results = read_jsonl(checkpoint_file)
        if [item.get("question") for item in rag_results] != test_data["questions"]:
            raise ValueError(f"已有 RAG 结果与当前测试集不匹配: {checkpoint_file}")
        logger.info(f"复用已有 RAG 结果: {len(rag_results)} 个问题")
    else:
        rag_results = run_rag_with_checkpoint(rag, test_data["questions"], checkpoint_file, logger)
        logger.info(f"RAG查询完成: {len(rag_results)} 个问题")

    rag_results_file = outputs_dir / f"{args.run_name}_rag_results.json"
    rag_results_file.write_text(json.dumps(rag_results, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"RAG结果已保存: {rag_results_file}")

    logger.info("开始RAGAS评估...")
    evaluator = RAGASEvaluator(
        model=generation_config["model"],
        embedding_model_name=config["embedding"]["model_name"],
    )
    evaluation_result = evaluator.evaluate_from_results(
        rag_results=rag_results,
        ground_truths=test_data["ground_truths"],
        metrics=config["evaluation"]["metrics"],
    )

    logger.info(f"平均分: {evaluation_result['average_score']:.4f}")
    for metric, score in evaluation_result["scores"].items():
        logger.info(f"  {metric}: {score:.4f}")

    badcases = evaluator.analyze_badcases(
        rag_results=rag_results,
        ground_truths=test_data["ground_truths"],
        sample_scores=evaluation_result.get("sample_scores", []),
        threshold=0.5,
    )
    error_type_counts = evaluator.count_error_types(badcases)
    write_jsonl(badcases, outputs_dir / f"{args.run_name}_badcases.jsonl", pretty=True)

    evaluator.generate_report(
        evaluation_result=evaluation_result,
        badcases=badcases,
        output_file=outputs_dir / f"{args.run_name}_evaluation_report.json",
    )
    readable_report_file = reports_dir / (
        "ragas_evaluation_report.md"
        if args.run_name == "v3_stage6"
        else f"{args.run_name}_ragas_evaluation_report.md"
    )
    generate_readable_report(
        evaluation_result=evaluation_result,
        badcases=badcases,
        target_scores=config["evaluation"]["target_scores"],
        error_type_counts=error_type_counts,
        output_file=readable_report_file,
    )
    logger.info(f"v3 RAGAS可读报告已生成: {readable_report_file}")


if __name__ == "__main__":
    main()
