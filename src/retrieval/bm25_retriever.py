"""轻量BM25关键词检索"""
import math
import re
from collections import Counter
from typing import Any, Dict, List

import jieba


class BM25Retriever:
    """基于jieba分词的BM25检索器"""

    def __init__(self, chunks: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.documents = [chunk.get("text", "") for chunk in chunks]
        self.tokenized_documents = [self.tokenize(text) for text in self.documents]
        self.document_lengths = [len(tokens) for tokens in self.tokenized_documents]
        self.avgdl = sum(self.document_lengths) / len(self.document_lengths) if self.document_lengths else 0
        self.term_frequencies = [Counter(tokens) for tokens in self.tokenized_documents]
        self.document_frequencies = self._build_document_frequencies()
        self.idf = self._build_idf()

    def tokenize(self, text: str) -> List[str]:
        """对中文、英文、数字混合文本分词"""
        normalized = re.sub(r"\s+", " ", text or "")
        tokens = []
        for token in jieba.cut(normalized):
            token = token.strip().lower()
            if len(token) >= 2:
                tokens.append(token)
        tokens.extend(match.lower() for match in re.findall(r"\d+(?:\.\d+)?%?|[A-Za-z]+(?:-[A-Za-z]+)?", normalized))
        return tokens

    def _build_document_frequencies(self) -> Counter:
        frequencies = Counter()
        for tokens in self.tokenized_documents:
            frequencies.update(set(tokens))
        return frequencies

    def _build_idf(self) -> Dict[str, float]:
        total_documents = len(self.tokenized_documents)
        return {
            term: math.log(1 + (total_documents - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in self.document_frequencies.items()
        }

    def score(self, query_tokens: List[str], document_index: int) -> float:
        """计算单个文档的BM25分数"""
        score = 0.0
        frequencies = self.term_frequencies[document_index]
        document_length = self.document_lengths[document_index]
        for term in query_tokens:
            if term not in frequencies:
                continue
            term_frequency = frequencies[term]
            denominator = term_frequency + self.k1 * (1 - self.b + self.b * document_length / self.avgdl)
            score += self.idf.get(term, 0.0) * term_frequency * (self.k1 + 1) / denominator
        return score

    def search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """返回BM25排序结果"""
        query_tokens = self.tokenize(query)
        scored = []
        for index, chunk in enumerate(self.chunks):
            bm25_score = self.score(query_tokens, index)
            if bm25_score <= 0:
                continue
            result = {
                "id": chunk["chunk_id"],
                "text": chunk.get("text", ""),
                "metadata": chunk.get("metadata", {}),
                "score": bm25_score,
                "bm25_score": bm25_score,
            }
            result["metadata"] = dict(result["metadata"])
            result["metadata"].setdefault("document_name", chunk.get("document_name", ""))
            result["metadata"].setdefault("parent_id", chunk.get("parent_id", ""))
            result["metadata"].setdefault("chunk_type", chunk.get("chunk_type", ""))
            result["metadata"].setdefault("start_pos", chunk.get("start_pos", 0))
            result["metadata"].setdefault("end_pos", chunk.get("end_pos", 0))
            scored.append(result)
        return sorted(scored, key=lambda item: item["bm25_score"], reverse=True)[:top_k]
