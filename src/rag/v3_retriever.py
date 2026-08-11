"""V3 Stage 6 检索链路"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.embedding import BGEEmbedder
from src.retrieval import (
    BM25Retriever,
    ContextExpander,
    CrossEncoderReranker,
    HybridRetriever,
    select_mmr,
)
from src.utils import get_path, read_jsonl
from src.vectorstore import ChromaStore

from .retriever import Retriever


class V3Stage6Retriever:
    """BGE + BM25 + RRF + reranker + MMR + sibling 上下文扩展检索器"""

    def __init__(
        self,
        semantic_retriever: Retriever,
        bm25_retriever: BM25Retriever,
        hybrid_retriever: HybridRetriever,
        reranker: Optional[CrossEncoderReranker],
        context_expander: ContextExpander,
        embedder: BGEEmbedder,
        retrieval_config: Dict[str, Any],
        reranker_config: Dict[str, Any],
        context_config: Dict[str, Any],
    ):
        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.context_expander = context_expander
        self.embedder = embedder
        self.retrieval_config = retrieval_config
        self.reranker_config = reranker_config
        self.context_config = context_config
        self._reranker_cache: Dict[str, List[Dict[str, Any]]] = {}

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        final_top_k = top_k or self.retrieval_config["final_top_k"]
        candidates = self._get_reranked_candidates(query)
        selected = self._select_mmr(query, candidates, final_top_k)
        expanded = self.context_expander.expand_results(
            selected,
            sibling_window=self.context_config["sibling_window"],
            max_context_chars=self.context_config["max_context_chars"],
        )
        return self._strip_embeddings(expanded)

    def format_contexts(self, results: List[Dict[str, Any]]) -> str:
        contexts = []
        for index, result in enumerate(results, 1):
            doc_name = result.get("metadata", {}).get("document_name", "Unknown")
            text = result.get("text", "")
            contexts.append(f"[文档{index}: {doc_name}]\n{text}")
        return "\n\n".join(contexts)

    def _get_reranked_candidates(self, query: str) -> List[Dict[str, Any]]:
        if query in self._reranker_cache:
            return self._reranker_cache[query]

        candidates = self.hybrid_retriever.hybrid_search(
            query,
            semantic_top_k=self.retrieval_config["semantic_candidate_k"],
            bm25_top_k=self.retrieval_config["bm25_candidate_k"],
            fused_top_k=self.reranker_config["input_top_k"],
        )
        if self.reranker:
            candidates = self.reranker.rerank(
                query,
                candidates,
                top_k=self.reranker_config["input_top_k"],
            )
        self._reranker_cache[query] = candidates
        return candidates

    def _select_mmr(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        query_embedding = self.embedder.embed_query(query)
        candidate_texts = [item.get("text", "") for item in candidates]
        candidate_embeddings = (
            self.embedder.embed_documents(candidate_texts)
            if candidate_texts
            else []
        )
        enriched_candidates = []
        for item, embedding in zip(candidates, candidate_embeddings):
            enriched = dict(item)
            enriched["embedding"] = embedding
            enriched_candidates.append(enriched)
        return select_mmr(
            enriched_candidates,
            query_embedding=query_embedding,
            top_k=top_k,
            lambda_mult=self.retrieval_config["mmr_lambda"],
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


def flatten_child_chunks(
    chunks_data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    chunks = []
    for doc_data in chunks_data:
        chunks.extend(doc_data.get("child_chunks", []))
    return chunks


def build_v3_retriever(
    config: Dict[str, Any],
) -> V3Stage6Retriever:
    embedding_config = config["embedding"]
    embedder = BGEEmbedder(
        model_name=embedding_config["model_name"],
        device=embedding_config["device"],
        batch_size=embedding_config["batch_size"],
    )

    store = ChromaStore(
        persist_directory=str(get_path(config, "chroma_db")),
        collection_name=config["vectorstore"]["collection_name"],
        distance_metric=config["vectorstore"]["distance_metric"],
    )

    retrieval_config = config["retrieval"]
    semantic_retriever = Retriever(
        vectorstore=store,
        embedder=embedder,
        top_k=retrieval_config["baseline_top_k"],
        score_threshold=retrieval_config["score_threshold"],
    )

    chunks_data = read_jsonl(get_path(config, "processed_chunks") / "chunks.jsonl")
    child_chunks = flatten_child_chunks(chunks_data)
    bm25_retriever = BM25Retriever(child_chunks)
    hybrid_retriever = HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        rrf_k=retrieval_config["rrf_k"],
    )

    reranker_config = config["reranker"]
    reranker = None
    if reranker_config.get("enabled") and reranker_config.get("model_name"):
        reranker = CrossEncoderReranker(
            model_name=reranker_config["model_name"],
            device=reranker_config["device"],
            batch_size=reranker_config["batch_size"],
        )

    return V3Stage6Retriever(
        semantic_retriever=semantic_retriever,
        bm25_retriever=bm25_retriever,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        context_expander=ContextExpander(chunks_data),
        embedder=embedder,
        retrieval_config=retrieval_config,
        reranker_config=reranker_config,
        context_config=config["context_expansion"],
    )


def v3_run_parameters(
    config: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "processed_chunks": str(get_path(config, "processed_chunks")),
        "chroma_db": str(get_path(config, "chroma_db")),
        "collection_name": config["vectorstore"]["collection_name"],
        "embedding_model": config["embedding"]["model_name"],
        "semantic_candidate_k": config["retrieval"]["semantic_candidate_k"],
        "bm25_candidate_k": config["retrieval"]["bm25_candidate_k"],
        "rrf_k": config["retrieval"]["rrf_k"],
        "reranker_enabled": config["reranker"]["enabled"],
        "reranker_model": config["reranker"]["model_name"],
        "reranker_input_top_k": config["reranker"]["input_top_k"],
        "sibling_window": config["context_expansion"]["sibling_window"],
        "max_context_chars": config["context_expansion"]["max_context_chars"],
        "mmr_lambda": config["retrieval"]["mmr_lambda"],
        "final_top_k": config["retrieval"]["final_top_k"],
        "generation_model": config["generation"]["model"],
        "generation_temperature": config["generation"]["temperature"],
        "generation_max_tokens": config["generation"]["max_tokens"],
    }
