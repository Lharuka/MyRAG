"""
MyRAG RAG 高级模块

包含 LLM 生成、重排序、查询扩展、RRF 融合等高级功能
"""

from .llm_generator import (
    BaseLLM,
    RemoteLLM,
    RAGGenerator,
    RAGPromptTemplate,
    get_llm,
    # 向后兼容
    MoonshotLLM
)
from .reranker import (
    BaseReranker,
    RemoteReranker,
    LocalReranker,
    get_reranker,
    # 向后兼容
    SiliconFlowReranker
)
from .query_expansion import QueryExpansion, QueryRouter
from .rrf_fusion import RRFFusion, SimpleFusion
from .rag_chain import RAGChain, AdvancedRAGChain

__all__ = [
    'BaseLLM',
    'RemoteLLM',
    'RAGGenerator',
    'RAGPromptTemplate',
    'get_llm',
    'MoonshotLLM',  # 向后兼容
    'BaseReranker',
    'RemoteReranker',
    'LocalReranker',
    'get_reranker',
    'SiliconFlowReranker',  # 向后兼容
    'QueryExpansion',
    'QueryRouter',
    'RRFFusion',
    'SimpleFusion',
    'RAGChain',
    'AdvancedRAGChain',
]
