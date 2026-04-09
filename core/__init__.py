"""
MyRAG 核心模块

包含文档处理、Embedding、向量存储等基础功能
"""

from .document_processor import DocumentProcessor, quick_process
from .pdf_loader import CustomizedOcrPdfLoader
from .doc_loader import CustomizedOcrDocLoader
from .text_splitter import ChineseRecursiveTextSplitter, ChineseTextSplitter, split_documents
from .multi_vector import generate_multi_vectors, split_smaller_chunks, generate_text_summaries
from .embeddings import (
    BaseEmbedding,
    RemoteEmbeddings, 
    LocalEmbeddings, 
    get_embedding,
    # 向后兼容
    SiliconFlowEmbeddings
)
from .vectorstore import ChromaVectorStore
from .ocr_utils import get_rapid_ocr

__all__ = [
    'DocumentProcessor',
    'quick_process',
    'CustomizedOcrPdfLoader',
    'CustomizedOcrDocLoader',
    'ChineseRecursiveTextSplitter',
    'ChineseTextSplitter',
    'split_documents',
    'generate_multi_vectors',
    'split_smaller_chunks',
    'generate_text_summaries',
    'BaseEmbedding',
    'RemoteEmbeddings',
    'LocalEmbeddings',
    'get_embedding',
    'SiliconFlowEmbeddings',  # 向后兼容
    'ChromaVectorStore',
    'get_rapid_ocr',
]
