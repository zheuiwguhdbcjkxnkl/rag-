"""V6 Query 路由器"""
from __future__ import annotations

import re
from typing import Any, Dict, List


class QueryRouter:
    """根据问题意图选择最合适的 Query 表达"""

    ENTITY_MARKERS = (
        "中金公司",
        "国电电力",
        "同仁堂",
        "润本股份",
        "芯片发展报告",
        "人工智能",
        "DeepSeek",
        "Agent",
    )
    KEYWORD_MARKERS = (
        "多少",
        "是多少",
        "占比",
        "规模",
        "收入",
        "利润",
        "净利润",
        "毛利率",
        "净利率",
        "增长率",
        "数值",
        "金额",
    )
    SEMANTIC_MARKERS = (
        "为什么",
        "为何",
        "原因",
        "分别",
        "比较",
        "相比",
        "差异",
        "区分",
        "传导",
        "影响",
        "投资逻辑",
        "核心竞争力",
        "证据",
        "依据",
        "是否",
        "能否",
        "可否",
        "综合",
        "说明了什么",
    )

    def route(
        self,
        question: str,
        standalone_query: str,
        keyword_query: str,
    ) -> Dict[str, Any]:
        semantic_hits = [
            marker for marker in self.SEMANTIC_MARKERS if marker in question
        ]
        keyword_hits = [
            marker for marker in self.KEYWORD_MARKERS if marker in question
        ]
        entity_hits = [
            marker for marker in self.ENTITY_MARKERS if marker in question
        ]
        explicit_cross_document = bool(
            re.search(r"综合(?:五份|多份)?材料|跨文档|放在一起看", question)
        )
        cross_document = explicit_cross_document or len(entity_hits) >= 2

        if semantic_hits or cross_document:
            route = "standalone"
            selected_query = standalone_query
            reason = "保留因果、比较、分别、传导或跨文档关系"
        elif keyword_hits:
            route = "keyword"
            selected_query = keyword_query
            reason = "直接事实、数字或指标查询"
        else:
            route = "original"
            selected_query = question
            reason = "未命中明确规则，保留原始问题"

        return {
            "route": route,
            "selected_query": selected_query,
            "route_reason": reason,
            "semantic_markers": semantic_hits,
            "keyword_markers": keyword_hits,
            "entity_markers": entity_hits,
            "cross_document": cross_document,
        }

    def route_batch(
        self,
        query_items: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        routed = []
        for item in query_items:
            routed.append({
                **item,
                **self.route(
                    question=item["question"],
                    standalone_query=item["standalone_query"],
                    keyword_query=item["keyword_query"],
                ),
            })
        return routed
