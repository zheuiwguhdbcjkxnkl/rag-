"""Chroma向量存储"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger
import chromadb
from chromadb.config import Settings


class ChromaStore:
    """Chroma向量数据库封装"""

    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "financial_rag_baseline",
        distance_metric: str = "cosine"
    ):
        """
        初始化Chroma存储

        Args:
            persist_directory: 持久化目录
            collection_name: 集合名称
            distance_metric: 距离度量 ('cosine', 'l2', 'ip')
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        logger.info(f"初始化Chroma向量库: {persist_directory}")

        # 创建Chroma客户端
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # 映射距离度量
        metric_map = {
            "cosine": "cosine",
            "l2": "l2",
            "ip": "ip"  # inner product
        }
        hnsw_space = metric_map.get(distance_metric, "cosine")

        # 获取或创建集合
        try:
            self.collection = self.client.get_collection(name=collection_name)
            logger.info(f"加载已有集合: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": hnsw_space}
            )
            logger.info(f"创建新集合: {collection_name}")

    def add_documents(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ):
        """
        批量添加文档

        Args:
            ids: 文档ID列表
            embeddings: 向量列表
            documents: 文档文本列表
            metadatas: 元数据列表
        """
        if metadatas is None:
            metadatas = [{}] * len(ids)

        # 确保metadata中的值都是基本类型
        processed_metadatas = []
        for meta in metadatas:
            processed_meta = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    processed_meta[k] = v
                else:
                    processed_meta[k] = str(v)
            processed_metadatas.append(processed_meta)

        logger.info(f"添加 {len(ids)} 个文档到向量库")

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=processed_metadatas
        )

        logger.info("文档写入完成")

    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 3,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        查询向量库

        Args:
            query_embeddings: 查询向量列表
            n_results: 返回结果数
            where: 元数据过滤条件
            where_document: 文档内容过滤条件

        Returns:
            查询结果
        """
        results = self.collection.query(
            query_embeddings=query_embeddings,
            n_results=n_results,
            where=where,
            where_document=where_document,
            include=["documents", "metadatas", "distances"]
        )

        return results

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 3,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        单个查询的简化接口

        Args:
            query_embedding: 查询向量
            top_k: 返回结果数
            filter_dict: 过滤条件

        Returns:
            结果列表 [{'id': ..., 'text': ..., 'metadata': ..., 'score': ...}, ...]
        """
        results = self.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_dict
        )

        # 格式化结果
        formatted_results = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for idx in range(len(results['ids'][0])):
                formatted_results.append({
                    'id': results['ids'][0][idx],
                    'text': results['documents'][0][idx],
                    'metadata': results['metadatas'][0][idx],
                    'score': results['distances'][0][idx]
                })

        return formatted_results

    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        count = self.collection.count()
        return {
            'name': self.collection_name,
            'count': count,
            'persist_directory': str(self.persist_directory)
        }

    def delete_collection(self):
        """删除集合"""
        self.client.delete_collection(name=self.collection_name)
        logger.info(f"集合已删除: {self.collection_name}")

    def reset(self):
        """重置向量库"""
        self.delete_collection()
        self.__init__(
            str(self.persist_directory),
            self.collection_name
        )
        logger.info("向量库已重置")
