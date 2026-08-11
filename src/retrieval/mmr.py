"""MMR多样性选择"""
from typing import Any, Dict, List

import numpy as np


def cosine_similarity(left: List[float], right: List[float]) -> float:
    """计算余弦相似度"""
    left_vector = np.array(left)
    right_vector = np.array(right)
    denominator = np.linalg.norm(left_vector) * np.linalg.norm(right_vector)
    if denominator == 0:
        return 0.0
    return float(np.dot(left_vector, right_vector) / denominator)


def select_mmr(
    candidates: List[Dict[str, Any]],
    query_embedding: List[float],
    top_k: int = 3,
    lambda_mult: float = 0.7,
) -> List[Dict[str, Any]]:
    """从候选集中选择兼顾相关性和多样性的结果"""
    remaining = [item for item in candidates if item.get("embedding") is not None]
    selected = []

    while remaining and len(selected) < top_k:
        best_item = None
        best_score = None
        for item in remaining:
            relevance = cosine_similarity(query_embedding, item["embedding"])
            diversity_penalty = 0.0
            if selected:
                diversity_penalty = max(cosine_similarity(item["embedding"], chosen["embedding"]) for chosen in selected)
            mmr_score = lambda_mult * relevance - (1 - lambda_mult) * diversity_penalty
            if best_score is None or mmr_score > best_score:
                best_score = mmr_score
                best_item = item
        best_item = dict(best_item)
        best_item["mmr_score"] = best_score
        selected.append(best_item)
        remaining = [item for item in remaining if item["id"] != best_item["id"]]

    if len(selected) < top_k:
        selected_ids = {item["id"] for item in selected}
        for item in candidates:
            if item["id"] not in selected_ids:
                selected.append(item)
            if len(selected) >= top_k:
                break
    return selected[:top_k]
