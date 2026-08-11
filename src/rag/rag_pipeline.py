"""RAG流水线"""
from __future__ import annotations

from typing import Any, Dict, List

from .retriever import Retriever
from .generator import DeepSeekGenerator


class RAGPipeline:
    """检索-生成流水线"""

    def __init__(self, retriever: Retriever, generator: DeepSeekGenerator):
        self.retriever = retriever
        self.generator = generator

    def query(self, question: str, return_contexts: bool = False) -> Dict[str, Any]:
        results = self.retriever.retrieve(question)
        contexts_text = self.retriever.format_contexts(results)
        answer, usage = self.generator.generate(question, contexts_text)

        output = {
            "question": question,
            "answer": answer,
            "retrieved_count": len(results),
            "usage": usage,
            "model": self.generator.model,
        }
        if return_contexts:
            output["contexts"] = results
        return output

    def batch_query(self, questions: List[str], return_contexts: bool = False) -> List[Dict[str, Any]]:
        return [self.query(question, return_contexts=return_contexts) for question in questions]
