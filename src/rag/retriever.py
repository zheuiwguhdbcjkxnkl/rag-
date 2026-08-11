"""检索器"""
from typing import List, Dict, Any, Optional
from loguru import logger


class Retriever:
    """文档检索器"""

    def __init__(
        self,
        vectorstore,
        embedder,
        top_k: int = 3,
        score_threshold: float = 0.0
    ):
        """
        初始化检索器

        Args:
            vectorstore: 向量存储
            embedder: Embedding模型
            top_k: 返回top-k个结果
            score_threshold: 相似度阈值
        """
        self.vectorstore = vectorstore
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold

        logger.info(f"检索器初始化: top_k={top_k}, threshold={score_threshold}")

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        检索相关文档

        Args:
            query: 查询文本
            top_k: 返回结果数（可选，默认使用初始化的值）
            filter_dict: 过滤条件

        Returns:
            检索结果列表
        """
        if top_k is None:
            top_k = self.top_k

        logger.debug(f"检索查询: {query[:50]}...")

        # 向量化查询
        query_embedding = self.embedder.embed_query(query)

        # 检索
        results = self.vectorstore.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_dict=filter_dict
        )

        # Chroma返回的是距离，cosine距离越小越相关；score_threshold=0表示不过滤
        if self.score_threshold > 0:
            filtered_results = [
                r for r in results
                if r['score'] <= self.score_threshold
            ]
        else:
            filtered_results = results

        logger.debug(f"检索到 {len(filtered_results)} 个结果")

        return filtered_results

    def retrieve_with_parent(
        self,
        query: str,
        chunks_data: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        检索并返回父块上下文

        Args:
            query: 查询文本
            chunks_data: 完整的分块数据（包含父子关系）
            top_k: 返回结果数

        Returns:
            包含父块上下文的检索结果
        """
        # 先检索子块
        child_results = self.retrieve(query, top_k)

        # 构建父块映射
        parent_map = {}
        for doc_data in chunks_data:
            for parent_chunk in doc_data.get('parent_chunks', []):
                parent_map[parent_chunk['chunk_id']] = parent_chunk

        # 为每个子块找到对应的父块
        results_with_parent = []
        for result in child_results:
            parent_id = result['metadata'].get('parent_id')
            parent_chunk = parent_map.get(parent_id)

            results_with_parent.append({
                'child': result,
                'parent': parent_chunk,
                'score': result['score']
            })

        return results_with_parent

    def format_contexts(self, results: List[Dict[str, Any]]) -> str:
        """
        格式化检索结果为上下文字符串

        Args:
            results: 检索结果

        Returns:
            格式化的上下文
        """
        contexts = []

        for idx, result in enumerate(results, 1):
            text = result.get('text', '')
            doc_name = result.get('metadata', {}).get('document_name', 'Unknown')

            context = f"[文档{idx}: {doc_name}]\n{text}"
            contexts.append(context)

        return "\n\n".join(contexts)
