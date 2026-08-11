"""多路检索结果融合"""
from typing import Any, Dict, List


def reciprocal_rank_fusion(
    ranked_lists: List[List[Dict[str, Any]]],
    top_k: int = 20,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """使用RRF融合多路排序结果"""
    fused = {}
    for source_index, ranked_list in enumerate(ranked_lists):
        source_name = f"source_{source_index}"
        for rank, item in enumerate(ranked_list, 1):
            item_id = item["id"]
            if item_id not in fused:
                fused[item_id] = dict(item)
                fused[item_id]["rrf_score"] = 0.0
                fused[item_id]["rank_sources"] = {}
            fused[item_id]["rrf_score"] += 1.0 / (rrf_k + rank)
            fused[item_id]["rank_sources"][source_name] = rank

    return sorted(
        fused.values(),
        key=lambda item: item.get("rrf_score", 0.0),
        reverse=True,
    )[:top_k]
