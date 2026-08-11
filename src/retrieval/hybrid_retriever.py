"""语义检索与关键词检索混合召回"""
from typing import Any, Dict, List

from .rank_fusion import reciprocal_rank_fusion


class HybridRetriever:
    """BGE语义检索 + BM25关键词检索 + RRF融合"""

    def __init__(self, semantic_retriever, bm25_retriever, rrf_k: int = 60):
        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def semantic_search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """执行语义检索"""
        results = self.semantic_retriever.retrieve(query, top_k=top_k)
        for result in results:
            result["semantic_distance"] = result.get("score")
        return results

    def keyword_search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """执行关键词检索"""
        return self.bm25_retriever.search(query, top_k=top_k)

    def hybrid_search(
        self,
        query: str,
        semantic_top_k: int = 20,
        bm25_top_k: int = 20,
        fused_top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """执行混合检索并融合排序"""
        semantic_results = self.semantic_search(query, semantic_top_k)
        keyword_results = self.keyword_search(query, bm25_top_k)
        fused = reciprocal_rank_fusion(
            [semantic_results, keyword_results],
            top_k=fused_top_k,
            rrf_k=self.rrf_k,
        )
        for item in fused:
            item["retrieval_stage"] = "hybrid_rrf"
        return fused
