"""BGE中文向量化封装"""
from __future__ import annotations

from pathlib import Path
from typing import List

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError("需要安装 sentence-transformers 才能使用 BGEEmbedder") from exc


class BGEEmbedder:
    """BGE-large-zh-v1.5 embedding 封装"""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: List[str], show_progress: bool = False) -> List[List[float]]:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        ).tolist()

    def embed_query(self, query: str) -> List[float]:
        query_with_prefix = f"为这个句子生成表示以用于检索相关文章：{query}"
        return self.model.encode(
            [query_with_prefix],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
        )[0].tolist()
