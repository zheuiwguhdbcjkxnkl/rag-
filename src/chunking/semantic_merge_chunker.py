"""语义融合分块器"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
from loguru import logger
import numpy as np
from sentence_transformers import SentenceTransformer

from .parent_child_chunker import Chunk, ParentChildChunker


@dataclass
class SemanticMergeResult:
    merged_chunks: List[Chunk]
    merge_pairs: List[Dict[str, Any]]
    candidate_pairs: List[Dict[str, Any]]


class SemanticMergeChunker(ParentChildChunker):
    """在 parent-child 基础上对同一 parent 内相邻 child chunks 做语义融合"""

    def __init__(
        self,
        parent_min_size: int = 800,
        parent_max_size: int = 1000,
        parent_overlap: int = 50,
        child_min_size: int = 200,
        child_max_size: int = 300,
        child_overlap: int = 30,
        similarity_threshold: float = 0.8,
        min_merge_tokens: int = 200,
        max_merge_tokens: int = 600,
        embedding_model_name: str = "D:/UserData/Documents/zg5/5 模型/bge-large-zh-v1.5",
        device: str = "cpu",
    ):
        super().__init__(
            parent_min_size=parent_min_size,
            parent_max_size=parent_max_size,
            parent_overlap=parent_overlap,
            child_min_size=child_min_size,
            child_max_size=child_max_size,
            child_overlap=child_overlap,
        )
        self.similarity_threshold = similarity_threshold
        self.min_merge_tokens = min_merge_tokens
        self.max_merge_tokens = max_merge_tokens
        self.embedder = SentenceTransformer(embedding_model_name, device=device)
        logger.info(
            f"语义融合分块器初始化: threshold={similarity_threshold}, "
            f"min_merge_tokens={min_merge_tokens}, max_merge_tokens={max_merge_tokens}"
        )

    def _normalize_text(self, text: str) -> str:
        return " ".join(text.split())

    def _token_count(self, text: str) -> int:
        return len(self.tokenize(text))

    def _cosine_similarity(self, left_text: str, right_text: str) -> float:
        texts = [self._normalize_text(left_text), self._normalize_text(right_text)]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True)
        return float(np.dot(embeddings[0], embeddings[1]))

    def _merge_text_without_overlap(self, left: Chunk, right: Chunk) -> str:
        right_tokens = self.tokenize(right.text)
        overlap_tokens = max(0, left.end_pos - right.start_pos)
        non_overlapping_right = "".join(right_tokens[overlap_tokens:])
        return f"{left.text}\n{non_overlapping_right}".strip()

    def _source_ids(self, left: Chunk, right: Chunk) -> List[str]:
        source_ids = list(left.metadata.get("merge_source_ids", [left.chunk_id]))
        source_ids.extend(right.metadata.get("merge_source_ids", [right.chunk_id]))
        return source_ids

    def _merge_child_pair(self, left: Chunk, right: Chunk, merge_index: int) -> Chunk:
        merged_text = self._merge_text_without_overlap(left, right)
        return Chunk(
            chunk_id=f"{left.parent_id}_merged_{merge_index}",
            document_name=left.document_name,
            chunk_type="child_merged",
            parent_id=left.parent_id,
            text=merged_text,
            metadata={
                **left.metadata,
                "semantic_merged": True,
                "merge_source_ids": self._source_ids(left, right),
                "similarity_threshold": self.similarity_threshold,
                "max_merge_tokens": self.max_merge_tokens,
            },
            start_pos=left.start_pos,
            end_pos=right.end_pos,
        )

    def merge_children(self, children: List[Chunk]) -> SemanticMergeResult:
        if not children:
            return SemanticMergeResult(merged_chunks=[], merge_pairs=[], candidate_pairs=[])

        merged_chunks: List[Chunk] = []
        merge_pairs: List[Dict[str, Any]] = []
        candidate_pairs: List[Dict[str, Any]] = []
        buffer_chunk = children[0]
        merge_index = 0

        for next_chunk in children[1:]:
            candidate_text = self._merge_text_without_overlap(buffer_chunk, next_chunk)
            candidate_tokens = self._token_count(candidate_text)
            similarity = self._cosine_similarity(buffer_chunk.text, next_chunk.text)
            should_merge = (
                candidate_tokens <= self.max_merge_tokens
                and similarity >= self.similarity_threshold
            )
            if candidate_tokens < self.min_merge_tokens:
                should_merge = True

            candidate_record = {
                "left_chunk_id": buffer_chunk.chunk_id,
                "right_chunk_id": next_chunk.chunk_id,
                "parent_id": buffer_chunk.parent_id,
                "document_name": buffer_chunk.document_name,
                "similarity": similarity,
                "candidate_tokens": candidate_tokens,
                "candidate_chars": len(candidate_text),
                "threshold": self.similarity_threshold,
                "max_merge_tokens": self.max_merge_tokens,
                "merged": should_merge,
                "blocked_by_max_tokens": candidate_tokens > self.max_merge_tokens,
            }
            candidate_pairs.append(candidate_record)

            if should_merge:
                merged_chunk = self._merge_child_pair(buffer_chunk, next_chunk, merge_index)
                merge_pairs.append(
                    {
                        "merged_chunk_id": merged_chunk.chunk_id,
                        "source_ids": self._source_ids(buffer_chunk, next_chunk),
                        "reason": "min_merge_tokens" if candidate_tokens < self.min_merge_tokens else "semantic_similarity",
                        "similarity": similarity,
                        "candidate_tokens": candidate_tokens,
                    }
                )
                buffer_chunk = merged_chunk
                merge_index += 1
            else:
                merged_chunks.append(buffer_chunk)
                buffer_chunk = next_chunk

        merged_chunks.append(buffer_chunk)
        return SemanticMergeResult(
            merged_chunks=merged_chunks,
            merge_pairs=merge_pairs,
            candidate_pairs=candidate_pairs,
        )

    def chunk_document(self, document_name: str, text: str, metadata: Dict[str, Any] = None) -> Dict[str, List[Any]]:
        base_result = super().chunk_document(document_name, text, metadata)
        merged_result = []
        merge_pairs = []
        candidate_pairs = []

        children_by_parent: Dict[str, List[Chunk]] = {}
        for child in base_result["children"]:
            children_by_parent.setdefault(child.parent_id or "", []).append(child)

        for parent in base_result["parents"]:
            parent_children = children_by_parent.get(parent.chunk_id, [])
            result = self.merge_children(parent_children)
            merged_result.extend(result.merged_chunks)
            merge_pairs.extend(result.merge_pairs)
            candidate_pairs.extend(result.candidate_pairs)

        logger.info(
            f"文档 {document_name} 语义融合完成: "
            f"原始子块 {len(base_result['children'])} -> 融合后 {len(merged_result)}"
        )

        return {
            "parents": base_result["parents"],
            "children": merged_result,
            "merge_pairs": merge_pairs,
            "candidate_pairs": candidate_pairs,
        }
