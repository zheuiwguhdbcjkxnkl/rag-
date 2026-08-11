"""V5 多表示 Query 完整 RAGAS 评估"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation import RAGASEvaluator
from src.rag import DeepSeekGenerator, V5MultiQueryRetriever, build_v3_retriever, v3_run_parameters
from src.utils import get_path, load_config, read_jsonl, setup_logger, write_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="V5 多表示 Query 完整评估")
    parser.add_argument("--variant", required=True, choices=["v5_standalone", "v5_multi_query_fusion"])
    parser.add_argument("--evaluation-only", action="store_true")
    return parser.parse_args()


def load_inputs(config):
    test_items = read_jsonl(get_path(config, "test_dataset"))
    query_items = read_jsonl(get_path(config, "outputs") / "v5_structured_queries.jsonl")
    expected = [(item["id"], item["question"]) for item in test_items]
    actual = [(item.get("id"), item.get("question")) for item in query_items]
    if actual != expected:
        raise ValueError("V5 结构化 Query 与测试集不一致")
    return test_items, query_items


def ensure_metadata(outputs_dir, run_name, parameters):
    path = outputs_dir / f"{run_name}_run_metadata.json"
    artifacts = [
        outputs_dir / f"{run_name}_rag_results.jsonl",
        outputs_dir / f"{run_name}_evaluation_report.json",
    ]
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != parameters:
            raise ValueError(f"{run_name} 已绑定其他参数")
        return
    if any(item.exists() for item in artifacts):
        raise ValueError(f"{run_name} 存在无元数据旧产物")
    path.write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")


def run_with_checkpoint(retriever, generator, query_items, mode, checkpoint, logger):
    results = read_jsonl(checkpoint) if checkpoint.exists() else []
    expected = [item["question"] for item in query_items[:len(results)]]
    if [item.get("question") for item in results] != expected:
        raise ValueError(f"断点与当前测试集不匹配: {checkpoint}")

    for index, query_item in enumerate(query_items[len(results):], start=len(results) + 1):
        logger.info(f"执行 {mode} RAG 查询: {index}/{len(query_items)}")
        last_error = None
        for attempt in range(1, 4):
            try:
                contexts = retriever.retrieve(
                    original_query=query_item["question"],
                    standalone_query=query_item["standalone_query"],
                    keyword_query=query_item["keyword_query"],
                    mode=mode,
                )
                context_text = retriever.format_contexts(contexts)
                answer, usage = generator.generate(query_item["question"], context_text)
                results.append({
                    "id": query_item["id"],
                    "question": query_item["question"],
                    "standalone_query": query_item["standalone_query"],
                    "keyword_query": query_item["keyword_query"],
                    "rewrite_validation": query_item["rewrite_validation"],
                    "answer": answer,
                    "retrieved_count": len(contexts),
                    "usage": usage,
                    "model": generator.model,
                    "contexts": contexts,
                })
                write_jsonl(results, checkpoint, pretty=True)
                break
            except Exception as exc:
                last_error = exc
                logger.warning(f"第{index}题第{attempt}次失败: {exc}")
                if attempt < 3:
                    time.sleep(5 * attempt)
        else:
            results.append({
                "id": query_item["id"],
                "question": query_item["question"],
                "standalone_query": query_item["standalone_query"],
                "keyword_query": query_item["keyword_query"],
                "answer": "",
                "retrieved_count": 0,
                "usage": {},
                "model": generator.model,
                "contexts": [],
                "error": str(last_error),
            })
            write_jsonl(results, checkpoint, pretty=True)
    return results


def valid_counts(result, metrics):
    return {
        metric: sum(
            isinstance(item.get("scores", {}).get(metric), (int, float))
            for item in result.get("sample_scores", [])
        )
        for metric in metrics
    }


def write_report(run_name, mode, evaluation, badcases, counts, output_file):
    lines = [
        f"# {run_name} RAGAS 评估报告",
        "",
        f"- 检索模式：`{mode}`",
        "- 原问题用于答案生成和 RAGAS。",
        "",
        f"- 平均分：{evaluation['average_score']:.4f}",
        f"- Badcase：{len(badcases)}",
        "",
        "| 指标 | 得分 | 有效样本 |",
        "|---|---:|---:|",
    ]
    for metric, score in evaluation["scores"].items():
        lines.append(f"| {metric} | {score:.4f} | {counts[metric]}/{evaluation['total_samples']} |")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    logger = setup_logger()
    config = load_config("configs/v5_multi_query_config.yaml")
    test_items, query_items = load_inputs(config)
    outputs_dir = get_path(config, "outputs")
    reports_dir = get_path(config, "reports")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    variant = config["variants"][args.variant]
    mode = variant["mode"]
    query_summary = json.loads(
        (outputs_dir / "v5_structured_queries_summary.json").read_text(encoding="utf-8")
    )
    parameters = {
        "run_name": args.variant,
        "variant_mode": mode,
        **v3_run_parameters(config),
        "query_rewrite_prompt_sha256": query_summary["prompt_sha256"],
        "query_rewrite_model": query_summary["model"],
        "query_rewrite_temperature": query_summary["temperature"],
    }
    ensure_metadata(outputs_dir, args.variant, parameters)

    checkpoint = outputs_dir / f"{args.variant}_rag_results.jsonl"
    if args.evaluation_only:
        results = read_jsonl(checkpoint)
    else:
        retriever = V5MultiQueryRetriever(build_v3_retriever(config))
        generation = config["generation"]
        generator = DeepSeekGenerator(
            model=generation["model"],
            temperature=generation["temperature"],
            max_tokens=generation["max_tokens"],
        )
        results = run_with_checkpoint(
            retriever, generator, query_items, mode, checkpoint, logger
        )
    if [item.get("question") for item in results] != [item["question"] for item in test_items]:
        raise ValueError("V5 RAG 结果与测试集不一致")

    (outputs_dir / f"{args.variant}_rag_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    generation = config["generation"]
    evaluator = RAGASEvaluator(
        model=generation["model"],
        embedding_model_name=config["embedding"]["model_name"],
    )
    evaluation = evaluator.evaluate_from_results(
        results,
        [item["ground_truth"] for item in test_items],
        config["evaluation"]["metrics"],
    )
    badcases = evaluator.analyze_badcases(
        results,
        [item["ground_truth"] for item in test_items],
        evaluation.get("sample_scores", []),
        threshold=0.5,
    )
    write_jsonl(badcases, outputs_dir / f"{args.variant}_badcases.jsonl", pretty=True)
    evaluator.generate_report(
        evaluation, badcases, outputs_dir / f"{args.variant}_evaluation_report.json"
    )
    counts = valid_counts(evaluation, config["evaluation"]["metrics"])
    (outputs_dir / f"{args.variant}_run_summary.json").write_text(
        json.dumps({"valid_metric_counts": counts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(
        args.variant,
        mode,
        evaluation,
        badcases,
        counts,
        reports_dir / f"{args.variant}_ragas_evaluation_report.md",
    )
    logger.info(f"{args.variant} 平均分: {evaluation['average_score']:.4f}")


if __name__ == "__main__":
    main()
