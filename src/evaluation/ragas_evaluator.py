"""RAGAS评估器"""
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from loguru import logger
from datasets import Dataset
from ragas import evaluate
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import (
    context_recall,
    faithfulness,
    answer_relevancy,
    context_precision,
)
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceBgeEmbeddings


class RAGASEvaluator:
    """RAGAS评估框架封装"""

    def __init__(
        self,
        model: str = "deepseek-chat",
        embedding_model_name: str = "D:/UserData/Documents/zg5/5 模型/bge-large-zh-v1.5",
    ):
        """初始化RAGAS评估器 - 使用DeepSeek兼容OpenAI接口"""
        deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        if not deepseek_api_key:
            raise ValueError("未找到DEEPSEEK_API_KEY环境变量")

        langchain_llm = ChatOpenAI(
            model=model,
            temperature=0,
            api_key=deepseek_api_key,
            base_url="https://api.deepseek.com",
            streaming=False,
        )
        self.llm = LangchainLLMWrapper(langchain_llm, bypass_n=True)

        self.embeddings = HuggingFaceBgeEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.metrics = {
            "context_recall": context_recall,
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "context_precision": context_precision,
        }

        logger.info("RAGAS评估器初始化完成 - DeepSeek + BGE")

    def prepare_dataset(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
    ) -> Dataset:
        """准备评估数据集"""
        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
        dataset = Dataset.from_dict(data)
        logger.info(f"评估数据集准备完成: {len(dataset)} 条")
        return dataset

    def evaluate(self, dataset: Dataset, metrics: Optional[List[str]] = None) -> Dict[str, Any]:
        """执行RAGAS评估"""
        if metrics is None:
            metrics_names = list(self.metrics.keys())
        else:
            metrics_names = [metric for metric in metrics if metric in self.metrics]

        metrics_to_use = [self.metrics[metric] for metric in metrics_names]
        logger.info(f"开始RAGAS评估，指标: {metrics_names}")

        try:
            raw_result = evaluate(
                dataset=dataset,
                metrics=metrics_to_use,
                llm=self.llm,
                embeddings=self.embeddings,
            )
            scores, sample_scores = self._extract_scores(raw_result, metrics_names, len(dataset))
            average_score = (
                sum(scores.values()) / len(scores)
                if scores else 0.0
            )

            evaluation_result = {
                "scores": scores,
                "sample_scores": sample_scores,
                "average_score": average_score,
                "total_samples": len(dataset),
            }

            logger.info(f"评估完成 - 平均分: {average_score:.4f}")
            for metric, score in scores.items():
                logger.info(f"  {metric}: {score:.4f}")

            return evaluation_result

        except Exception as e:
            logger.error(f"评估失败: {str(e)}")
            return {
                "scores": {metric: 0.0 for metric in metrics_names},
                "sample_scores": [],
                "average_score": 0.0,
                "total_samples": len(dataset),
                "error": str(e),
            }

    def _extract_scores(self, raw_result: Any, metrics_names: List[str], total_samples: int):
        """从不同版本RAGAS结果中提取总分和逐样本分"""
        result_dict = self._to_result_dict(raw_result)
        sample_rows = self._to_sample_rows(raw_result, result_dict)
        scores = {}
        sample_scores = [
            {"index": idx, "scores": {}}
            for idx in range(total_samples)
        ]

        for metric_name in metrics_names:
            values = self._metric_values(metric_name, result_dict, sample_rows, total_samples)
            numeric_values = [
                float(value)
                for value in values
                if self._is_valid_score(value)
            ]
            scores[metric_name] = (
                float(sum(numeric_values) / len(numeric_values))
                if numeric_values else self._safe_float(result_dict.get(metric_name), default=0.0)
            )
            for idx, value in enumerate(values[:total_samples]):
                sample_scores[idx]["scores"][metric_name] = self._safe_float(value, default=None)

        return scores, sample_scores

    def _is_valid_score(self, value: Any) -> bool:
        """判断是否为可用分数"""
        return isinstance(value, (int, float)) and not math.isnan(float(value))

    def _safe_float(self, value: Any, default: Optional[float] = 0.0) -> Optional[float]:
        """安全转换分数，NaN转为默认值"""
        if not self._is_valid_score(value):
            return default
        return float(value)

    def _to_result_dict(self, raw_result: Any) -> Dict[str, Any]:
        """转换RAGAS总结果为字典"""
        if isinstance(raw_result, dict):
            return raw_result
        if hasattr(raw_result, "to_pandas"):
            try:
                return raw_result.to_pandas().to_dict(orient="list")
            except Exception:
                pass
        if hasattr(raw_result, "_repr_dict"):
            try:
                return raw_result._repr_dict
            except Exception:
                pass
        try:
            return dict(raw_result)
        except Exception:
            return {}

    def _to_sample_rows(self, raw_result: Any, result_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
        """提取逐样本行"""
        if hasattr(raw_result, "to_pandas"):
            try:
                return raw_result.to_pandas().to_dict(orient="records")
            except Exception:
                pass
        if all(isinstance(value, list) for value in result_dict.values()):
            length = max((len(value) for value in result_dict.values()), default=0)
            return [
                {key: value[idx] for key, value in result_dict.items() if idx < len(value)}
                for idx in range(length)
            ]
        return []

    def _metric_values(
        self,
        metric_name: str,
        result_dict: Dict[str, Any],
        sample_rows: List[Dict[str, Any]],
        total_samples: int,
    ) -> List[Any]:
        """提取某个指标的逐样本值"""
        if sample_rows and metric_name in sample_rows[0]:
            return [row.get(metric_name) for row in sample_rows]

        value = result_dict.get(metric_name)
        if isinstance(value, list):
            return value
        if isinstance(value, (int, float)):
            return [float(value)] * total_samples
        return [None] * total_samples

    def evaluate_from_results(
        self,
        rag_results: List[Dict[str, Any]],
        ground_truths: List[str],
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """从RAG查询结果进行评估"""
        questions = [result["question"] for result in rag_results]
        answers = [result["answer"] for result in rag_results]
        contexts = [
            [context["text"] for context in result.get("contexts", [])]
            for result in rag_results
        ]

        dataset = self.prepare_dataset(questions, answers, contexts, ground_truths)
        return self.evaluate(dataset, metrics=metrics)

    def analyze_badcases(
        self,
        rag_results: List[Dict[str, Any]],
        ground_truths: List[str],
        sample_scores: List[Dict[str, Any]],
        threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """分析badcase并标注错误类型"""
        badcases = []

        for idx, result in enumerate(rag_results):
            scores = sample_scores[idx].get("scores", {}) if idx < len(sample_scores) else {}
            error_types = self._classify_error_types(result, scores, threshold)

            if not error_types:
                continue

            badcases.append({
                "index": idx,
                "question": result["question"],
                "answer": result["answer"],
                "ground_truth": ground_truths[idx] if idx < len(ground_truths) else "",
                "contexts": result.get("contexts", []),
                "scores": scores,
                "error_types": error_types,
                "retrieved_count": result.get("retrieved_count", 0),
            })

        logger.info(f"发现 {len(badcases)} 个badcase (阈值: {threshold})")
        return badcases

    def _classify_error_types(
        self,
        result: Dict[str, Any],
        scores: Dict[str, Optional[float]],
        threshold: float,
    ) -> List[str]:
        """根据RAGAS指标和运行状态分类badcase"""
        error_types = []

        if result.get("retrieved_count", 0) == 0:
            error_types.append("retrieval_missing")
        if result.get("error"):
            error_types.append("generation_error")

        metric_error_map = {
            "context_recall": "retrieval_recall_low",
            "context_precision": "retrieval_precision_low",
            "faithfulness": "hallucination_or_unfaithful",
            "answer_relevancy": "answer_not_relevant",
        }

        for metric_name, error_type in metric_error_map.items():
            score = scores.get(metric_name)
            if self._is_valid_score(score) and score < threshold:
                error_types.append(error_type)

        if result.get("answer", "").startswith("抱歉"):
            error_types.append("no_answer")

        return sorted(set(error_types))

    def generate_report(
        self,
        evaluation_result: Dict[str, Any],
        badcases: List[Dict[str, Any]],
        output_file: Path,
    ):
        """生成JSON评估报告"""
        total_samples = evaluation_result["total_samples"]
        report = {
            "summary": {
                "average_score": evaluation_result["average_score"],
                "total_samples": total_samples,
                "badcase_count": len(badcases),
                "badcase_rate": len(badcases) / total_samples if total_samples > 0 else 0,
            },
            "scores": evaluation_result["scores"],
            "sample_scores": evaluation_result.get("sample_scores", []),
            "badcase_error_type_counts": self.count_error_types(badcases),
            "badcases": badcases,
        }

        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        logger.info(f"评估报告已生成: {output_file}")

    def count_error_types(self, badcases: List[Dict[str, Any]]) -> Dict[str, int]:
        """统计badcase错误类型"""
        counts = {}
        for badcase in badcases:
            for error_type in badcase.get("error_types", []):
                counts[error_type] = counts.get(error_type, 0) + 1
        return counts
