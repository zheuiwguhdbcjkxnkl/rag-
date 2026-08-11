"""V5 多表示 Query 检索链路"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.retrieval import reciprocal_rank_fusion, select_mmr

from .v3_retriever import V3Stage6Retriever


class V5MultiQueryRetriever:
    """支持完整问句检索和原始/完整/关键词分路融合"""

    def __init__(self, base_retriever: V3Stage6Retriever):
        self.base = base_retriever

    def retrieve(
        self,
        original_query: str,
        standalone_query: str,
        keyword_query: str,
        mode: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if mode == "standalone":
            return self.base.retrieve(standalone_query, top_k=top_k)
        if mode != "fusion":
            raise ValueError(f"不支持的 v5 检索模式: {mode}")
        return self._retrieve_fusion(
            original_query,
            standalone_query,
            keyword_query,
            top_k=top_k,
        )

    def format_contexts(self, results: List[Dict[str, Any]]) -> str:
        return self.base.format_contexts(results)

    def _retrieve_fusion(
        self,
        original_query: str,
        standalone_query: str,
        keyword_query: str,
        top_k: Optional[int],
    ) -> List[Dict[str, Any]]:
        retrieval_config = self.base.retrieval_config
        reranker_config = self.base.reranker_config
        final_top_k = top_k or retrieval_config["final_top_k"]

        ranked_lists = [
            self.base.hybrid_retriever.semantic_search(
                original_query,
                retrieval_config["semantic_candidate_k"],
            ),
        ]
        if standalone_query != original_query:
            ranked_lists.append(
                self.base.hybrid_retriever.semantic_search(
                    standalone_query,
                    retrieval_config["semantic_candidate_k"],
                )
            )
        ranked_lists.append(
            self.base.hybrid_retriever.keyword_search(
                original_query,
                retrieval_config["bm25_candidate_k"],
            )
        )
        if keyword_query != original_query:
            ranked_lists.append(
                self.base.hybrid_retriever.keyword_search(
                    keyword_query,
                    retrieval_config["bm25_candidate_k"],
                )
            )
        candidates = reciprocal_rank_fusion(
            ranked_lists,
            top_k=reranker_config["input_top_k"],
            rrf_k=retrieval_config["rrf_k"],
        )
        for candidate in candidates:
            candidate["retrieval_stage"] = "v5_multi_query_rrf"

        if self.base.reranker:
            candidates = self.base.reranker.rerank(
                standalone_query,
                candidates,
                top_k=reranker_config["input_top_k"],
            )

        selected = self._select_mmr(
            standalone_query,
            candidates,
            final_top_k,
        )
        expanded = self.base.context_expander.expand_results(
            selected,
            sibling_window=self.base.context_config["sibling_window"],
            max_context_chars=self.base.context_config["max_context_chars"],
        )
        return self._strip_embeddings(expanded)

    def _select_mmr(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        query_embedding = self.base.embedder.embed_query(query)
        texts = [item.get("text", "") for item in candidates]
        embeddings = (
            self.base.embedder.embed_documents(texts)
            if texts
            else []
        )
        enriched = []
        for item, embedding in zip(candidates, embeddings):
            candidate = dict(item)
            candidate["embedding"] = embedding
            enriched.append(candidate)
        return select_mmr(
            enriched,
            query_embedding=query_embedding,
            top_k=top_k,
            lambda_mult=self.base.retrieval_config["mmr_lambda"],
        )

    def _strip_embeddings(
        self,
        results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        stripped = []
        for result in results:
            item = dict(result)
            item.pop("embedding", None)
            stripped.append(item)
        return stripped
