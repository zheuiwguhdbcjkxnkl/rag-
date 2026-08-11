"""V4 Query 改写完整 RAGAS 评估"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation import RAGASEvaluator
from src.rag import (
    DeepSeekGenerator,
    DeepSeekQueryRewriter,
    build_v3_retriever,
    v3_run_parameters,
)
from src.utils import get_path, load_config, read_jsonl, setup_logger, write_jsonl


RUN_NAME = "v4_query_rewrite"


def load_test_dataset(test_file: Path) -> Dict[str, Any]:
    items = read_jsonl(test_file)
    return {
        "items": items,
        "questions": [item["question"] for item in items],
        "ground_truths": [item["ground_truth"] for item in items],
    }


def ensure_run_metadata(
    outputs_dir: Path,
    parameters: Dict[str, Any],
) -> None:
    metadata_file = outputs_dir / f"{RUN_NAME}_run_metadata.json"
    artifacts = [
        outputs_dir / f"{RUN_NAME}_rag_results.jsonl",
        outputs_dir / f"{RUN_NAME}_rag_results.json",
        outputs_dir / f"{RUN_NAME}_badcases.jsonl",
        outputs_dir / f"{RUN_NAME}_evaluation_report.json",
    ]
    if metadata_file.exists():
        existing = json.loads(metadata_file.read_text(encoding="utf-8"))
        if existing != parameters:
            raise ValueError(
                f"{RUN_NAME} 已绑定其他参数，请迁移旧产物后重新运行。"
            )
        return
    if any(path.exists() for path in artifacts):
        raise ValueError(
            f"{RUN_NAME} 存在旧产物但缺少参数元数据，拒绝自动复用。"
        )
    metadata_file.write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def rewrite_with_fallback(
    rewriter: DeepSeekQueryRewriter,
    question: str,
    logger,
    max_retries: int,
) -> Dict[str, Any]:
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            result = rewriter.rewrite(question)
            retrieval_query = result["retrieval_query"]
            return {
                "retrieval_query": retrieval_query,
                "rewrite_status": "success",
                "rewrite_changed": retrieval_query != question,
                "rewrite_error": "",
                "rewrite_usage": result.get("rewrite_usage", {}),
            }
        except Exception as exc:
            last_error = exc
            logger.warning(f"Query 改写第{attempt}次失败: {exc}")
            if attempt < max_retries:
                time.sleep(5 * attempt)

    return {
        "retrieval_query": question,
        "rewrite_status": "fallback",
        "rewrite_changed": False,
        "rewrite_error": str(last_error),
        "rewrite_usage": {},
    }


def run_v4_with_checkpoint(
    retriever,
    generator: DeepSeekGenerator,
    rewriter: DeepSeekQueryRewriter,
    questions: List[str],
    checkpoint_file: Path,
    logger,
    rewrite_max_retries: int,
    generation_max_retries: int = 3,
) -> List[Dict[str, Any]]:
    results = []
    if checkpoint_file.exists():
        results = read_jsonl(checkpoint_file)
        checkpoint_questions = [item.get("question") for item in results]
        if checkpoint_questions != questions[:len(results)]:
            raise ValueError(f"断点文件与当前测试集不匹配: {checkpoint_file}")
        logger.info(f"检测到已有 v4 断点结果: {len(results)} 条")

    start_index = len(results)
    for index, question in enumerate(
        questions[start_index:],
        start=start_index + 1,
    ):
        logger.info(f"执行 v4 RAG 查询: {index}/{len(questions)}")
        rewrite_result = rewrite_with_fallback(
            rewriter,
            question,
            logger,
            max_retries=rewrite_max_retries,
        )
        retrieval_query = rewrite_result["retrieval_query"]

        last_error = None
        for attempt in range(1, generation_max_retries + 1):
            try:
                contexts = retriever.retrieve(retrieval_query)
                contexts_text = retriever.format_contexts(contexts)
                answer, usage = generator.generate(question, contexts_text)
                result = {
                    "question": question,
                    **rewrite_result,
                    "answer": answer,
                    "retrieved_count": len(contexts),
                    "usage": usage,
                    "model": generator.model,
                    "contexts": contexts,
                }
                results.append(result)
                write_jsonl(results, checkpoint_file, pretty=True)
                break
            except Exception as exc:
                last_error = exc
                logger.warning(f"第{index}题第{attempt}次检索或生成失败: {exc}")
                if attempt < generation_max_retries:
                    time.sleep(5 * attempt)
        else:
            results.append({
                "question": question,
                **rewrite_result,
                "answer": "",
                "retrieved_count": 0,
                "usage": {},
                "model": generator.model,
                "contexts": [],
                "error": str(last_error),
            })
            write_jsonl(results, checkpoint_file, pretty=True)

    return results


def count_valid_scores(
    evaluation_result: Dict[str, Any],
    metric_names: List[str],
) -> Dict[str, int]:
    counts = {metric: 0 for metric in metric_names}
    for sample in evaluation_result.get("sample_scores", []):
        scores = sample.get("scores", {})
        for metric in metric_names:
            if isinstance(scores.get(metric), (int, float)):
                counts[metric] += 1
    return counts


def query_rewrite_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    success_count = sum(
        item.get("rewrite_status") == "success"
        for item in results
    )
    changed_count = sum(bool(item.get("rewrite_changed")) for item in results)
    fallback_count = sum(
        item.get("rewrite_status") == "fallback"
        for item in results
    )
    rewrite_tokens = sum(
        item.get("rewrite_usage", {}).get("total_tokens", 0) or 0
        for item in results
    )
    return {
        "success_count": success_count,
        "changed_count": changed_count,
        "fallback_count": fallback_count,
        "rewrite_total_tokens": rewrite_tokens,
    }


def write_readable_report(
    evaluation_result: Dict[str, Any],
    badcases: List[Dict[str, Any]],
    rewrite_summary: Dict[str, Any],
    valid_counts: Dict[str, int],
    output_file: Path,
) -> None:
    lines = [
        "# v4 Query 改写 RAGAS 评估报告",
        "",
        "- 唯一新增变量：DeepSeek 单轮 Query 改写。",
        "- 改写 Query 仅用于检索；原问题用于答案生成和 RAGAS。",
        "- 后续链路完全沿用 v3 正式参数。",
        "",
        "## 一、评估结果",
        "",
        f"- 测试集大小：{evaluation_result['total_samples']} 题",
        f"- 平均分：{evaluation_result['average_score']:.4f}",
        f"- Badcase 数量：{len(badcases)}",
        "",
        "| 指标 | 得分 | 有效样本 |",
        "|---|---:|---:|",
    ]
    for metric, score in evaluation_result["scores"].items():
        lines.append(
            f"| {metric} | {score:.4f} | "
            f"{valid_counts.get(metric, 0)}/{evaluation_result['total_samples']} |"
        )

    lines.extend([
        "",
        "## 二、Query 改写运行统计",
        "",
        f"- 改写成功：{rewrite_summary['success_count']} 题",
        f"- Query 发生变化：{rewrite_summary['changed_count']} 题",
        f"- 回退原问题：{rewrite_summary['fallback_count']} 题",
        f"- 改写总 token：{rewrite_summary['rewrite_total_tokens']}",
        "",
        "## 三、验收判断",
        "",
    ])
    if all(
        count == evaluation_result["total_samples"]
        for count in valid_counts.values()
    ):
        lines.append("- 四项 RAGAS 指标均覆盖全部测试样本。")
    else:
        lines.append("- RAGAS 存在无效样本，比较前必须先修复评估完整性。")
    if rewrite_summary["fallback_count"]:
        lines.append("- 存在 Query 改写失败回退，应在最终结论中单独复核。")
    else:
        lines.append("- 所有 Query 均完成改写，没有使用失败回退。")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    logger = setup_logger()
    logger.info("=" * 60)
    logger.info("V4 Query 改写: 完整 RAGAS 评估")
    logger.info("=" * 60)

    config = load_config("configs/v4_query_rewrite_config.yaml")
    test_data = load_test_dataset(get_path(config, "test_dataset"))
    outputs_dir = get_path(config, "outputs")
    reports_dir = get_path(config, "reports")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rewrite_config = config["query_rewrite"]
    run_parameters = {
        "run_name": RUN_NAME,
        **v3_run_parameters(config),
        "query_rewrite_enabled": rewrite_config["enabled"],
        "query_rewrite_model": rewrite_config["model"],
        "query_rewrite_temperature": rewrite_config["temperature"],
        "query_rewrite_max_tokens": rewrite_config["max_tokens"],
        "query_rewrite_max_retries": rewrite_config["max_retries"],
        "query_rewrite_prompt_sha256": hashlib.sha256(
            DeepSeekQueryRewriter.SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "retrieval_uses_rewritten_query": True,
        "generation_uses_original_question": True,
    }
    ensure_run_metadata(outputs_dir, run_parameters)

    retriever = build_v3_retriever(config)
    rewriter = DeepSeekQueryRewriter(
        model=rewrite_config["model"],
        temperature=rewrite_config["temperature"],
        max_tokens=rewrite_config["max_tokens"],
    )
    generation_config = config["generation"]
    generator = DeepSeekGenerator(
        model=generation_config["model"],
        temperature=generation_config["temperature"],
        max_tokens=generation_config["max_tokens"],
    )

    checkpoint_file = outputs_dir / f"{RUN_NAME}_rag_results.jsonl"
    rag_results = run_v4_with_checkpoint(
        retriever=retriever,
        generator=generator,
        rewriter=rewriter,
        questions=test_data["questions"],
        checkpoint_file=checkpoint_file,
        logger=logger,
        rewrite_max_retries=rewrite_config["max_retries"],
    )
    if [item.get("question") for item in rag_results] != test_data["questions"]:
        raise ValueError("v4 RAG 结果与当前测试集问题顺序不一致")

    (outputs_dir / f"{RUN_NAME}_rag_results.json").write_text(
        json.dumps(rag_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    evaluator = RAGASEvaluator(
        model=generation_config["model"],
        embedding_model_name=config["embedding"]["model_name"],
    )
    evaluation_result = evaluator.evaluate_from_results(
        rag_results=rag_results,
        ground_truths=test_data["ground_truths"],
        metrics=config["evaluation"]["metrics"],
    )
    badcases = evaluator.analyze_badcases(
        rag_results=rag_results,
        ground_truths=test_data["ground_truths"],
        sample_scores=evaluation_result.get("sample_scores", []),
        threshold=0.5,
    )
    write_jsonl(
        badcases,
        outputs_dir / f"{RUN_NAME}_badcases.jsonl",
        pretty=True,
    )
    evaluator.generate_report(
        evaluation_result=evaluation_result,
        badcases=badcases,
        output_file=outputs_dir / f"{RUN_NAME}_evaluation_report.json",
    )

    valid_counts = count_valid_scores(
        evaluation_result,
        config["evaluation"]["metrics"],
    )
    rewrite_summary = query_rewrite_summary(rag_results)
    run_summary = {
        "query_rewrite": rewrite_summary,
        "valid_metric_counts": valid_counts,
    }
    (outputs_dir / f"{RUN_NAME}_run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_readable_report(
        evaluation_result=evaluation_result,
        badcases=badcases,
        rewrite_summary=rewrite_summary,
        valid_counts=valid_counts,
        output_file=reports_dir / f"{RUN_NAME}_ragas_evaluation_report.md",
    )

    logger.info(f"v4 平均分: {evaluation_result['average_score']:.4f}")
    for metric, score in evaluation_result["scores"].items():
        logger.info(f"  {metric}: {score:.4f}")
    logger.info(f"v4 Badcase: {len(badcases)}")


if __name__ == "__main__":
    main()
