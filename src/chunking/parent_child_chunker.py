"""父子分块器"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger
import jieba
from dataclasses import dataclass, asdict


@dataclass
class Chunk:
    """文档块数据结构"""
    chunk_id: str
    document_name: str
    chunk_type: str  # 'parent' or 'child'
    parent_id: Optional[str]
    text: str
    metadata: Dict[str, Any]
    start_pos: int
    end_pos: int


class ParentChildChunker:
    """父子分块策略"""

    def __init__(
        self,
        parent_min_size: int = 800,
        parent_max_size: int = 1000,
        parent_overlap: int = 50,
        child_min_size: int = 200,
        child_max_size: int = 300,
        child_overlap: int = 30
    ):
        """
        初始化父子分块器

        Args:
            parent_min_size: 父块最小token数
            parent_max_size: 父块最大token数
            parent_overlap: 父块重叠token数
            child_min_size: 子块最小token数
            child_max_size: 子块最大token数
            child_overlap: 子块重叠token数
        """
        self.parent_min_size = parent_min_size
        self.parent_max_size = parent_max_size
        self.parent_overlap = parent_overlap
        self.child_min_size = child_min_size
        self.child_max_size = child_max_size
        self.child_overlap = child_overlap

        logger.info(f"父子分块器初始化: 父块({parent_min_size}-{parent_max_size}), "
                   f"子块({child_min_size}-{child_max_size})")

    def tokenize(self, text: str) -> List[str]:
        """
        使用jieba分词

        Args:
            text: 输入文本

        Returns:
            token列表
        """
        return list(jieba.cut(text))

    def chunk_text(
        self,
        text: str,
        min_size: int,
        max_size: int,
        overlap: int
    ) -> List[tuple]:
        """
        对文本进行分块

        Args:
            text: 输入文本
            min_size: 最小块大小
            max_size: 最大块大小
            overlap: 重叠大小

        Returns:
            分块结果 [(chunk_text, start_pos, end_pos), ...]
        """
        tokens = self.tokenize(text)
        chunks = []
        start = 0

        while start < len(tokens):
            # 确定块的结束位置
            end = min(start + max_size, len(tokens))

            # 如果剩余token太少，合并到当前块
            if len(tokens) - end < min_size:
                end = len(tokens)

            # 提取块
            chunk_tokens = tokens[start:end]
            chunk_text = ''.join(chunk_tokens)

            chunks.append((chunk_text, start, end))

            # 如果已到达末尾，退出
            if end >= len(tokens):
                break

            # 移动到下一个块，考虑重叠
            start = end - overlap

        return chunks

    def create_parent_chunks(
        self,
        document_name: str,
        text: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """
        创建父块

        Args:
            document_name: 文档名称
            text: 文档文本
            metadata: 元数据

        Returns:
            父块列表
        """
        parent_chunks = []
        chunks_data = self.chunk_text(
            text,
            self.parent_min_size,
            self.parent_max_size,
            self.parent_overlap
        )

        for idx, (chunk_text, start_pos, end_pos) in enumerate(chunks_data):
            chunk_id = f"{document_name}_parent_{idx}"

            parent_chunk = Chunk(
                chunk_id=chunk_id,
                document_name=document_name,
                chunk_type='parent',
                parent_id=None,
                text=chunk_text,
                metadata=metadata,
                start_pos=start_pos,
                end_pos=end_pos
            )

            parent_chunks.append(parent_chunk)

        logger.debug(f"文档 {document_name} 创建了 {len(parent_chunks)} 个父块")
        return parent_chunks

    def create_child_chunks(
        self,
        parent_chunk: Chunk
    ) -> List[Chunk]:
        """
        为父块创建子块

        Args:
            parent_chunk: 父块

        Returns:
            子块列表
        """
        child_chunks = []
        chunks_data = self.chunk_text(
            parent_chunk.text,
            self.child_min_size,
            self.child_max_size,
            self.child_overlap
        )

        for idx, (chunk_text, start_pos, end_pos) in enumerate(chunks_data):
            chunk_id = f"{parent_chunk.chunk_id}_child_{idx}"

            child_chunk = Chunk(
                chunk_id=chunk_id,
                document_name=parent_chunk.document_name,
                chunk_type='child',
                parent_id=parent_chunk.chunk_id,
                text=chunk_text,
                metadata=parent_chunk.metadata.copy(),
                start_pos=parent_chunk.start_pos + start_pos,
                end_pos=parent_chunk.start_pos + end_pos
            )

            child_chunks.append(child_chunk)

        return child_chunks

    def chunk_document(
        self,
        document_name: str,
        text: str,
        metadata: Dict[str, Any] = None
    ) -> Dict[str, List[Chunk]]:
        """
        对单个文档进行父子分块

        Args:
            document_name: 文档名称
            text: 文档文本
            metadata: 元数据

        Returns:
            {'parents': [...], 'children': [...]}
        """
        if metadata is None:
            metadata = {}

        logger.info(f"开始分块文档: {document_name}")

        # 创建父块
        parent_chunks = self.create_parent_chunks(document_name, text, metadata)

        # 为每个父块创建子块
        child_chunks = []
        for parent_chunk in parent_chunks:
            children = self.create_child_chunks(parent_chunk)
            child_chunks.extend(children)

        logger.info(f"文档 {document_name} 分块完成: "
                   f"{len(parent_chunks)} 个父块, {len(child_chunks)} 个子块")

        return {
            'parents': parent_chunks,
            'children': child_chunks
        }

    def process_multimodal_data(
        self,
        multimodal_data: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        处理多模态数据并进行分块

        Args:
            multimodal_data: 多模态增强后的数据

        Returns:
            分块结果
        """
        all_chunks = []

        for doc_data in multimodal_data:
            document_name = doc_data.get('document_name', 'unknown')
            parsed_data = doc_data.get('parsed_data', [])

            # 提取文档文本
            # 这里需要根据MinerU的实际输出格式调整
            if isinstance(parsed_data, list):
                # 假设parsed_data是blocks列表
                full_text = self._extract_text_from_blocks(parsed_data)
            elif isinstance(parsed_data, dict):
                full_text = parsed_data.get('text', '')
            else:
                full_text = str(parsed_data)

            if not full_text:
                logger.warning(f"文档 {document_name} 没有提取到文本")
                continue

            # 准备元数据
            metadata = {
                'source_path': doc_data.get('source_path', ''),
                'has_multimodal': 'multimodal_enhancements' in str(parsed_data)
            }

            # 分块
            chunks = self.chunk_document(document_name, full_text, metadata)

            all_chunks.append({
                'document_name': document_name,
                'parent_chunks': [asdict(c) for c in chunks['parents']],
                'child_chunks': [asdict(c) for c in chunks['children']]
            })

        return all_chunks

    def _extract_text_from_blocks(self, blocks: List[Dict[str, Any]]) -> str:
        """
        从blocks中提取文本

        Args:
            blocks: blocks列表或字典

        Returns:
            合并后的文本
        """
        # 如果是字典格式（PyPDF解析结果）
        if isinstance(blocks, dict):
            return blocks.get('text', '')

        # 如果是列表格式
        texts = []
        for block in blocks:
            # 提取文本内容
            if 'text' in block:
                texts.append(block['text'])

            # 添加多模态增强的描述
            if 'multimodal_enhancements' in block:
                for enhancement in block['multimodal_enhancements']:
                    if 'description' in enhancement:
                        texts.append(f"\n[图表描述: {enhancement['description']}]\n")

        return '\n'.join(texts)
