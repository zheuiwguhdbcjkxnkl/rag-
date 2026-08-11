"""可选CrossEncoder精排器"""
from pathlib import Path
from typing import Any, Dict, List

import torch


class CrossEncoderReranker:
    """使用本地SequenceClassification模型进行候选精排"""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 16, max_length: int = 1024):
        if not model_name:
            raise ValueError("未配置reranker模型路径，无法启用精排")
        try:
            from tokenizers import Tokenizer
            from transformers import AutoModelForSequenceClassification
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError("需要安装 transformers 和 tokenizers 才能使用CrossEncoderReranker") from exc

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = Tokenizer.from_file(str(Path(model_name) / "tokenizer.json"))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            local_files_only=True,
        ).to(device)
        self.model.eval()

    def _encode_batch(self, query: str, candidates: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """编码query与候选文本对"""
        encoded_items = [self.tokenizer.encode(query, item.get("text", "")) for item in candidates]
        input_ids = [encoding.ids[: self.max_length] for encoding in encoded_items]
        attention_masks = [encoding.attention_mask[: self.max_length] for encoding in encoded_items]
        max_length = max(len(ids) for ids in input_ids)
        padded_ids = []
        padded_masks = []
        for ids, mask in zip(input_ids, attention_masks):
            pad_length = max_length - len(ids)
            padded_ids.append(ids + [1] * pad_length)
            padded_masks.append(mask + [0] * pad_length)
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(padded_masks, dtype=torch.long, device=self.device),
        }

    def _predict_scores(self, query: str, candidates: List[Dict[str, Any]]) -> List[float]:
        """批量计算reranker分数"""
        scores = []
        with torch.no_grad():
            for start in range(0, len(candidates), self.batch_size):
                batch = candidates[start : start + self.batch_size]
                inputs = self._encode_batch(query, batch)
                logits = self.model(**inputs).logits.squeeze(-1)
                scores.extend(logits.detach().cpu().tolist())
        return [float(score) for score in scores]

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
        """对候选结果进行精排"""
        if not candidates:
            return []
        scores = self._predict_scores(query, candidates)
        reranked = []
        for item, score in zip(candidates, scores):
            result = dict(item)
            result["reranker_score"] = score
            reranked.append(result)
        return sorted(reranked, key=lambda item: item["reranker_score"], reverse=True)[:top_k]
