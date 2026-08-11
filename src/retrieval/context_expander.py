"""检索上下文扩展"""
from typing import Any, Dict, List


class ContextExpander:
    """基于parent/sibling关系扩展最终上下文"""

    def __init__(self, chunks_data: List[Dict[str, Any]]):
        self.child_map = {}
        self.parent_children = {}
        for doc_data in chunks_data:
            for child in doc_data.get("child_chunks", []):
                child_id = child["chunk_id"]
                parent_id = child.get("parent_id", "")
                self.child_map[child_id] = child
                self.parent_children.setdefault(parent_id, []).append(child)
        for children in self.parent_children.values():
            children.sort(key=lambda item: (item.get("start_pos", 0), item.get("chunk_id", "")))

    def expand_result(
        self,
        result: Dict[str, Any],
        sibling_window: int = 1,
        max_context_chars: int = 2200,
    ) -> Dict[str, Any]:
        """扩展单条检索结果的上下文文本"""
        chunk_id = result.get("id")
        child = self.child_map.get(chunk_id)
        if not child:
            return result

        siblings = self.parent_children.get(child.get("parent_id", ""), [])
        index = next((idx for idx, item in enumerate(siblings) if item.get("chunk_id") == chunk_id), None)
        if index is None:
            return result

        start = max(0, index - sibling_window)
        end = min(len(siblings), index + sibling_window + 1)
        expanded_children = siblings[start:end]
        texts = []
        for sibling in expanded_children:
            text = sibling.get("text", "")
            if text and text not in texts:
                texts.append(text)
        expanded_text = "\n".join(texts).strip()
        if len(expanded_text) > max_context_chars:
            expanded_text = expanded_text[:max_context_chars]

        expanded = dict(result)
        expanded["original_text"] = result.get("text", "")
        expanded["text"] = expanded_text or result.get("text", "")
        expanded["expanded_chunk_ids"] = [item.get("chunk_id") for item in expanded_children]
        expanded["context_expanded"] = True
        return expanded

    def expand_results(
        self,
        results: List[Dict[str, Any]],
        sibling_window: int = 1,
        max_context_chars: int = 2200,
    ) -> List[Dict[str, Any]]:
        """批量扩展检索结果"""
        return [
            self.expand_result(result, sibling_window=sibling_window, max_context_chars=max_context_chars)
            for result in results
        ]
