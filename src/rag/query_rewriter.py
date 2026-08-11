"""DeepSeek Query 改写器"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

try:
    import openai
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError("需要安装 openai 才能使用 DeepSeekQueryRewriter") from exc


class DeepSeekQueryRewriter:
    """将单轮问题改写为适合知识库检索的查询"""

    SYSTEM_PROMPT = (
        "你是金融RAG系统的查询改写器。你的任务是提升检索召回率，不是回答问题。"
        "必须严格保留原问题中的公司、时间、指标、比较对象、范围和意图；"
        "不得添加原问题没有的事实、结论、数字或实体；不得拆分为多个问题。"
        "删除口语和冗余表达，并补充原问题中已有概念的常见检索表述。"
        "只输出JSON对象，格式为：{\"rewritten_query\": \"...\"}。"
    )

    def __init__(
        self,
        model: str = "deepseek-chat",
        temperature: float = 0.0,
        max_tokens: int = 300,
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
                {
                    "role": "user",
                    "content": f"请改写以下查询：\n{question}",
                },
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content if response.choices else ""
        payload = json.loads(content or "{}")
        rewritten_query = payload.get("rewritten_query")
        if not isinstance(rewritten_query, str) or not rewritten_query.strip():
            raise ValueError("Query 改写结果为空或格式错误")
        usage = (
            response.usage.model_dump()
            if getattr(response, "usage", None)
            else {}
        )
        return {
            "retrieval_query": rewritten_query.strip(),
            "rewrite_usage": usage,
        }
