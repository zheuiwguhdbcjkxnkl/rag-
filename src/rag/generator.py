"""DeepSeek生成器"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

try:
    import openai
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError("需要安装 openai 才能使用 DeepSeekGenerator") from exc


class DeepSeekGenerator:
    """基于 DeepSeek OpenAI-compatible API 的生成器"""

    def __init__(self, model: str = "deepseek-chat", temperature: float = 0.1, max_tokens: int = 2000):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未找到 DEEPSEEK_API_KEY 环境变量")
        self.client = openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    def build_messages(self, question: str, contexts: str) -> List[Dict[str, str]]:
        system_prompt = (
            "你是一个金融RAG问答助手。请仅基于提供的上下文回答问题，"
            "优先使用上下文中的事实、数字和结论，不要编造。"
        )
        user_prompt = (
            f"上下文:\n{contexts}\n\n"
            f"问题: {question}\n\n"
            "请给出自然语言回答，并尽量简洁准确。"
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def generate(self, question: str, contexts: str) -> Tuple[str, Dict[str, Any]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.build_messages(question, contexts),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        answer = response.choices[0].message.content if response.choices else ""
        usage = response.usage.model_dump() if getattr(response, "usage", None) else {}
        return answer or "", usage
