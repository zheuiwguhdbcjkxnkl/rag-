"""V6 Query 路由完整 RAGAS 评估"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation import RAGASEvaluator
from src.rag import DeepSeekGenerator, QueryRouter, build_v3_retriever, v3_run_parameters
from src.utils import get_path, load_config, read_jsonl, setup_logger, write_jsonl

RUN_NAME = "v6_query_routing"


def load_inputs(config):
    test_items = read_jsonl(get_path(config, "test_dataset"))
    query_items = read_jsonl(get_path(config, "structured_queries"))
    expected = [(item["id"], item["question"]) for item in test_items]
    actual = [(item.get("id"), item.get("question")) for item in query_items]
    if actual != expected:
        raise ValueError("V6 结构化 Query 与测试集不一致")
    return test_items, query_items


def ensure_metadata(outputs_dir, parameters):
    metadata_file = outputs_dir / f"{RUN_NAME}_run_metadata.json"
    artifacts = [
        outputs_dir / f"{RUN_NAME}_rag_results.jsonl",
        outputs_dir / f"{RUN_NAME}_evaluation_report.json",
    ]
    if metadata_file.exists():
        existing = json.loads(metadata_file.read_text(encoding="utf-8"))
        if existing != parameters:
            raise ValueError("v6 run_name 已绑定其他参数")
        return
    if any(path.exists() for path in artifacts):
        raise ValueError("v6 已存在旧产物但缺少一致元数据")
    metadata_file.write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_with_checkpoint(retriever, generator, routed_items, checkpoint, logger):
    results = read_jsonl(checkpoint) if checkpoint.exists() else []
    expected = [item["question"] for item in routed_items[:len(results)]]
    if [item.get("question") for item in results] != expected:
        raise ValueError("v6 断点与当前测试集不匹配")

    for index, item in enumerate(routed_items[len(results):], start=len(results) + 1):
        logger.info(f"执行 v6 Query 路由: {index}/{len(routed_items)}")
        last_error = None
        for attempt in range(1, 4):
            try:
                contexts = retriever.retrieve(item["selected_query"])
                context_text = retriever.format_contexts(contexts)
                answer, usage = generator.generate(item["question"], context_text)
                results.append({
                    "id": item["id"],
                    "question": item["question"],
                    "standalone_query": item["standalone_query"],
                    "keyword_query": item["keyword_query"],
                    "selected_query": item["selected_query"],
                    "route": item["route"],
                    "route_reason": item["route_reason"],
                    "semantic_markers": item["semantic_markers"],
                    "keyword_markers": item["keyword_markers"],
                    "entity_markers": item["entity_markers"],
                    "cross_document": item["cross_document"],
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
                "id": item["id"],
                "question": item["question"],
                "standalone_query": item["standalone_query"],
                "keyword_query": item["keyword_query"],
                "selected_query": item["selected_query"],
                "route": item["route"],
                "route_reason": item["route_reason"],
                "answer": "",
                "retrieved_count": 0,
                "usage": {},
                "model": generator.model,
                "contexts": [],
                "error": str(last_error),
            })
            write_jsonl(results, checkpoint, pretty=True)
    return results


def count_routes(results):
    counts = {}
    for item in results:
        route = item.get("route", "unknown")
        counts[route] = counts.get(route, 0) + 1
    return counts


def count_valid(evaluation, metrics):
    return {
        metric: sum(
            isinstance(item.get("scores", {}).get(metric), (int, float))
            for item in evaluation.get("sample_scores", [])
        )
        for metric in metrics
    }


def write_readable_report(evaluation, badcases, routes, valid_counts, output_file):
    lines = [
        "# v6 Query 路由 RAGAS 评估报告",
        "",
        "- 直接事实/数字/指标问题使用 `keyword_query`。",
        "- 因果、比较、分别、传导、证据和跨文档问题使用 `standalone_query`。",
        "- 原始问题用于答案生成和 RAGAS。",
        "",
        f"- 平均分：{evaluation['average_score']:.4f}",
        f"- Badcase：{len(badcases)}",
        f"- 路由分布：{routes}",
        "",
        "| 指标 | 得分 | 有效样本 |",
        "|---|---:|---:|",
    ]
    for metric, score in evaluation["scores"].items():
        lines.append(
            f"| {metric} | {score:.4f} | "
            f"{valid_counts[metric]}/{evaluation['total_samples']} |"
        )
    lines.extend([
        "",
        "## 路由说明",
        "",
        "- 路由器使用可解释规则，不额外调用 LLM。",
        "- 结果中保存命中的 marker、路由理由和最终 selected_query。",
    ])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    logger = setup_logger()
    config = load_config("configs/v6_query_routing_config.yaml")
    test_items, query_items = load_inputs(config)
    router = QueryRouter()
    routed_items = router.route_batch(query_items)
    outputs_dir = get_path(config, "outputs")
    reports_dir = get_path(config, "reports")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    query_summary = json.loads(
        (get_path(config, "structured_queries").parent / "v5_structured_queries_summary.json")
        .read_text(encoding="utf-8")
    )
    parameters = {
        "run_name": RUN_NAME,
        **v3_run_parameters(config),
        "router_type": "rule_based",
        "router_source_prompt_sha256": query_summary["prompt_sha256"],
        "router_code_sha256": hashlib.sha256(
            (project_root / "src" / "rag" / "query_router.py").read_bytes()
        ).hexdigest(),
        "keyword_route_uses": "keyword_query",
        "semantic_route_uses": "standalone_query",
        "generation_uses": "original_question",
    }
    ensure_metadata(outputs_dir, parameters)
    routed_file = outputs_dir / "v6_routed_queries.jsonl"
    write_jsonl(routed_items, routed_file, pretty=True)

    retriever = build_v3_retriever(config)
    generation = config["generation"]
    generator = DeepSeekGenerator(
        model=generation["model"],
        temperature=generation["temperature"],
        max_tokens=generation["max_tokens"],
    )
    results = run_with_checkpoint(
        retriever,
        generator,
        routed_items,
        outputs_dir / f"{RUN_NAME}_rag_results.jsonl",
        logger,
    )
    if [item.get("question") for item in results] != [item["question"] for item in test_items]:
        raise ValueError("v6 结果与测试集不一致")
    (outputs_dir / f"{RUN_NAME}_rag_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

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
    write_jsonl(badcases, outputs_dir / f"{RUN_NAME}_badcases.jsonl", pretty=True)
    evaluator.generate_report(
        evaluation,
        badcases,
        outputs_dir / f"{RUN_NAME}_evaluation_report.json",
    )
    valid_counts = count_valid(evaluation, config["evaluation"]["metrics"])
    summary = {
        "routes": count_routes(results),
        "valid_metric_counts": valid_counts,
        "average_score": evaluation["average_score"],
        "badcase_count": len(badcases),
    }
    (outputs_dir / f"{RUN_NAME}_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_readable_report(
        evaluation,
        badcases,
        summary["routes"],
        valid_counts,
        reports_dir / f"{RUN_NAME}_ragas_evaluation_report.md",
    )
    logger.info(f"v6 平均分: {evaluation['average_score']:.4f}")


if __name__ == "__main__":
    main()
