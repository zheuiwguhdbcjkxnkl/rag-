"""DeepSeek 结构化多表示 Query 改写器"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

try:
    import openai
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError("需要安装 openai 才能使用 StructuredQueryRewriter") from exc


class StructuredQueryRewriter:
    """同时生成完整语义问句和 BM25 关键词 Query"""

    SYSTEM_PROMPT = (
        "你是金融RAG系统的查询改写器，不负责回答问题。"
        "请同时生成两种查询表达。"
        "standalone_query 必须是语法完整、可独立理解的中文问句，保留原问题中的公司、时间、指标、"
        "比较对象、范围和意图，并完整保留为什么、如何、分别、比较、传导、影响等关系。"
        "keyword_query 用于BM25检索，可以删除虚词，但必须保留实体、时间、指标和关键关系词。"
        "不得添加原问题没有的事实、结论、数字或实体，不得回答问题，不得拆分为多个问题。"
        "只输出JSON对象，格式为："
        "{\"standalone_query\": \"完整问句\", \"keyword_query\": \"关键词查询\"}。"
    )

    ENTITY_TERMS = (
        "中金公司",
        "国电电力",
        "同仁堂",
        "润本股份",
        "芯片发展报告",
        "人工智能",
        "DeepSeek",
        "Agent",
    )

    RELATION_GROUPS = {
        "cause": ("为什么", "原因", "为何"),
        "how": ("如何", "怎样", "怎么"),
        "separate": ("分别",),
        "compare": ("比较", "相比", "不同", "差异", "区分"),
        "transmission": ("传导",),
        "impact": ("影响",),
        "evidence": ("证据", "依据", "支持"),
        "whether": ("是否", "能否", "可否"),
    }

    def __init__(
        self,
        model: str = "deepseek-chat",
        temperature: float = 0.0,
        max_tokens: int = 400,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未找到 DEEPSEEK_API_KEY 环境变量")
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )

    def rewrite(self, question: str) -> Dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"请改写以下查询：\n{question}"},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content if response.choices else ""
        payload = json.loads(content or "{}")
        standalone_query = self._normalize_standalone(
            payload.get("standalone_query")
        )
        keyword_query = self._normalize_keyword(payload.get("keyword_query"))
        validation = self.validate_rewrite(
            question,
            standalone_query,
            keyword_query,
        )
        if not validation["valid"]:
            raise ValueError(
                "Query 改写语义校验失败: "
                + "; ".join(validation["errors"])
            )
        usage = (
            response.usage.model_dump()
            if getattr(response, "usage", None)
            else {}
        )
        return {
            "standalone_query": standalone_query,
            "keyword_query": keyword_query,
            "rewrite_validation": validation,
            "rewrite_usage": usage,
        }

    def _normalize_standalone(self, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("standalone_query 为空或格式错误")
        query = value.strip()
        if query[-1] not in "？?":
            query += "？"
        return query

    def _normalize_keyword(self, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("keyword_query 为空或格式错误")
        return re.sub(r"\s+", " ", value.strip())

    def validate_rewrite(
        self,
        question: str,
        standalone_query: str,
        keyword_query: str,
    ) -> Dict[str, Any]:
        errors: List[str] = []
        missing_relations = []
        for relation, markers in self.RELATION_GROUPS.items():
            if any(marker in question for marker in markers):
                if not any(marker in standalone_query for marker in markers):
                    missing_relations.append(relation)

        required_literals = self._required_literals(question)
        missing_literals = [
            literal
            for literal in required_literals
            if literal not in standalone_query
        ]
        if missing_relations:
            errors.append("完整问句缺少关系意图: " + ", ".join(missing_relations))
        if missing_literals:
            errors.append("完整问句缺少关键字面约束: " + ", ".join(missing_literals))
        if standalone_query[-1] not in "？?":
            errors.append("完整问句缺少问号")
        if len(keyword_query) < 4:
            errors.append("关键词 Query 过短")

        return {
            "valid": not errors,
            "errors": errors,
            "required_relations": [
                relation
                for relation, markers in self.RELATION_GROUPS.items()
                if any(marker in question for marker in markers)
            ],
            "missing_relations": missing_relations,
            "required_literals": required_literals,
            "missing_literals": missing_literals,
        }

    def _required_literals(self, question: str) -> List[str]:
        years = re.findall(
            r"\d{4}年(?:上半年|下半年|一季度|二季度|三季度|四季度)?",
            question,
        )
        quoted = [
            value.strip()
            for value in re.findall(r"[‘“\"]([^’”\"]+)[’”\"]", question)
            if value.strip()
        ]
        latin_terms = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", question)
        entities = [term for term in self.ENTITY_TERMS if term in question]
        return list(dict.fromkeys(years + quoted + latin_terms + entities))
