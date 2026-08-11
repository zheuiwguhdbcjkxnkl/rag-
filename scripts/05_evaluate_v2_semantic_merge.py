"""Phase 5 V2: 语义融合分块评估与Badcase分析"""
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, get_path, setup_logger, read_jsonl, write_jsonl
from src.embedding import BGEEmbedder
from src.vectorstore import ChromaStore
from src.rag import Retriever, DeepSeekGenerator, RAGPipeline
from src.evaluation import RAGASEvaluator


def load_test_dataset(test_file: Path) -> dict:
    test_items = read_jsonl(test_file)
    return {
        "questions": [item["question"] for item in test_items],
        "ground_truths": [item["ground_truth"] for item in test_items],
        "metadata": [item.get("metadata", {}) for item in test_items],
    }


def main():
    logger = setup_logger()
    logger.info("=" * 60)
    logger.info("Phase 5 V2: RAGAS评估与Badcase分析")
    logger.info("=" * 60)

    config = load_config("configs/v2_semantic_merge_config.yaml")
    logger.info("V2配置文件加载成功")

    test_dataset_path = Path(config["paths"]["test_dataset"])
    logger.info(f"加载测试集: {test_dataset_path}")
    test_data = load_test_dataset(test_dataset_path)
    logger.info(f"测试集大小: {len(test_data['questions'])} 题")

    logger.info("\n初始化RAG Pipeline...")
    embedding_config = config["embedding"]
    embedder = BGEEmbedder(
        model_name=embedding_config["model_name"],
        device=embedding_config["device"],
        batch_size=embedding_config["batch_size"],
    )

    vectorstore_config = config["vectorstore"]
    chroma_db_path = get_path(config, "chroma_db")
    store = ChromaStore(
        persist_directory=str(chroma_db_path),
        collection_name=vectorstore_config["collection_name"],
        distance_metric=vectorstore_config["distance_metric"],
    )

    retrieval_config = config["retrieval"]
    retriever = Retriever(
        vectorstore=store,
        embedder=embedder,
        top_k=retrieval_config["top_k"],
        score_threshold=retrieval_config["score_threshold"],
    )

    generation_config = config["generation"]
    generator = DeepSeekGenerator(
        model=generation_config["model"],
        temperature=generation_config["temperature"],
        max_tokens=generation_config["max_tokens"],
    )

    rag = RAGPipeline(retriever=retriever, generator=generator)
    logger.info("RAG Pipeline初始化完成")

    logger.info("\n=" * 60)
    logger.info("开始执行RAG查询...")
    logger.info("=" * 60)
    rag_results = rag.batch_query(test_data["questions"], return_contexts=True)
    logger.info(f"RAG查询完成: {len(rag_results)} 个问题")

    outputs_dir = get_path(config, "outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    rag_results_file = outputs_dir / "evaluation_rag_results.json"
    with rag_results_file.open("w", encoding="utf-8") as handle:
        json.dump(rag_results, handle, ensure_ascii=False, indent=2)

    rag_results_jsonl_file = outputs_dir / "evaluation_rag_results.jsonl"
    write_jsonl(rag_results, rag_results_jsonl_file, pretty=True)

    logger.info(f"RAG结果已保存: {rag_results_file}")
    logger.info(f"RAG结果JSONL已保存: {rag_results_jsonl_file}")

    logger.info("\n=" * 60)
    logger.info("开始RAGAS评估...")
    logger.info("=" * 60)

    evaluator = RAGASEvaluator()
    evaluation_result = evaluator.evaluate_from_results(
        rag_results=rag_results,
        ground_truths=test_data["ground_truths"],
    )

    logger.info("\n" + "=" * 60)
    logger.info("评估结果")
    logger.info("=" * 60)
    logger.info(f"平均分: {evaluation_result['average_score']:.4f}")
    logger.info("\n各项指标:")
    for metric, score in evaluation_result["scores"].items():
        logger.info(f"  {metric}: {score:.4f}")

    target_scores = config["evaluation"]["target_scores"]
    logger.info("\n目标达成情况:")
    logger.info(f"  平均分: {evaluation_result['average_score']:.4f} (目标: {target_scores['average']})")
    for metric, target in target_scores.items():
        if metric in evaluation_result["scores"]:
            actual = evaluation_result["scores"][metric]
            status = "✓" if actual >= target else "✗"
            logger.info(f"  {metric}: {actual:.4f} (目标: {target}) {status}")

    logger.info("\n=" * 60)
    logger.info("Badcase分析")
    logger.info("=" * 60)

    badcases = evaluator.analyze_badcases(
        rag_results=rag_results,
        ground_truths=test_data["ground_truths"],
        sample_scores=evaluation_result.get("sample_scores", []),
        threshold=0.5,
    )
    error_type_counts = evaluator.count_error_types(badcases)

    logger.info(f"发现 {len(badcases)} 个badcase")
    for error_type, count in error_type_counts.items():
        logger.info(f"  {error_type}: {count}")

    badcases_jsonl_file = outputs_dir / "badcases.jsonl"
    write_jsonl(badcases, badcases_jsonl_file, pretty=True)
    logger.info(f"Badcase JSONL已保存: {badcases_jsonl_file}")

    report_file = outputs_dir / "evaluation_report.json"
    evaluator.generate_report(
        evaluation_result=evaluation_result,
        badcases=badcases,
        output_file=report_file,
    )

    logger.info("=" * 60)
    logger.info("评估完成!")
    logger.info(f"评估报告: {report_file}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
