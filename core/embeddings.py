"""
Embedding 模块
支持 OpenAI 兼容的 API 和本地模型
"""

import os
from typing import List, Dict, Any
from abc import ABC, abstractmethod
from langchain_core.embeddings import Embeddings


class BaseEmbedding(ABC):
    """
    Embedding 基类
    
    定义统一的 Embedding 接口
    """
    
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """嵌入多个文档"""
        pass
    
    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """嵌入单个查询"""
        pass


class RemoteEmbeddings(BaseEmbedding, Embeddings):
    """
    远程 Embedding 模型封装
    
    支持 OpenAI 兼容的 API 接口，包括：
    - 硅基流动 (SiliconFlow)
    - OpenAI
    - 其他 OpenAI 兼容接口
    
    API 文档: https://docs.siliconflow.cn/api-reference/embeddings/create-embeddings
    
    使用示例:
        embedding = RemoteEmbeddings(
            api_key="your-api-key",
            model="BAAI/bge-m3"
        )
        
        # 嵌入单个文本
        query_embedding = embedding.embed_query("查询文本")
        
        # 嵌入多个文档
        doc_embeddings = embedding.embed_documents(["文档1", "文档2"])
    """
    
    def __init__(
        self,
        provider: str = "siliconflow",
        api_key: str = None,
        model: str = None,
        base_url: str = None,
        batch_size: int = 64,
        **kwargs
    ):
        """
        初始化远程 Embedding
        
        Args:
            provider: 供应商 (siliconflow, openai)
            api_key: API Key
            model: 模型名称
            base_url: API 基础 URL
            batch_size: 批处理大小
        """
        self.provider = provider
        self.api_key = api_key or self._get_api_key_from_env(provider)
        self.model = model or self._get_default_model(provider)
        self.base_url = base_url or self._get_default_base_url(provider)
        self.batch_size = batch_size
        
        if not self.api_key:
            raise ValueError(f"请提供 api_key 或设置 {provider.upper()}_API_KEY / EMBEDDING_API_KEY 环境变量")
        
        # 使用 OpenAI 兼容的客户端
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")
    
    def _get_api_key_from_env(self, provider: str) -> str:
        """从环境变量获取 API Key"""
        key = os.getenv("EMBEDDING_API_KEY")
        if key:
            return key
        # 向后兼容
        if provider == "siliconflow":
            return os.getenv("SILICONFLOW_API_KEY", "")
        elif provider == "openai":
            return os.getenv("OPENAI_API_KEY", "")
        return ""
    
    def _get_default_model(self, provider: str) -> str:
        """获取默认模型"""
        defaults = {
            "siliconflow": "BAAI/bge-m3",
            "openai": "text-embedding-3-small"
        }
        return defaults.get(provider, "BAAI/bge-m3")
    
    def _get_default_base_url(self, provider: str) -> str:
        """获取默认 Base URL"""
        defaults = {
            "siliconflow": "https://api.siliconflow.cn/v1",
            "openai": "https://api.openai.com/v1"
        }
        return defaults.get(provider, "https://api.siliconflow.cn/v1")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        嵌入多个文档
        
        Args:
            texts: 文本列表
        
        Returns:
            嵌入向量列表
        """
        all_embeddings = []
        
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                encoding_format="float"
            )
            
            # 按索引排序
            batch_embeddings = sorted(
                response.data,
                key=lambda x: x.index
            )
            all_embeddings.extend([item.embedding for item in batch_embeddings])
        
        return all_embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """
        嵌入单个查询文本
        
        Args:
            text: 查询文本
        
        Returns:
            嵌入向量
        """
        response = self.client.embeddings.create(
            model=self.model,
            input=text,
            encoding_format="float"
        )
        return response.data[0].embedding


class LocalEmbeddings(BaseEmbedding, Embeddings):
    """
    本地 Embedding 模型封装
    支持 HuggingFace/BGE 模型
    """
    
    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-m3",
        device: str = None,
        **kwargs
    ):
        """
        初始化本地 Embedding 模型
        
        Args:
            model_name_or_path: 模型名称或路径
            device: 运行设备 (cpu/cuda)，默认自动检测
        """
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            try:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            except ImportError:
                raise ImportError("请安装 langchain-huggingface: pip install langchain-huggingface")
        
        import torch
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model_kwargs = {"device": device}
        encode_kwargs = {"normalize_embeddings": True}
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name_or_path,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)


def get_embedding(
    provider: str = "remote",
    config: Dict[str, Any] = None,
    **kwargs
) -> Embeddings:
    """
    获取 Embedding 实例的便捷函数
    
    Args:
        provider: "remote" 或 "local"
        config: 配置字典
        **kwargs: 其他参数
    
    Returns:
        Embedding 实例
    """
    if config is None:
        from config import get_config
        config = get_config().get_embedding_config()
    
    if provider == "local":
        return LocalEmbeddings(**{**config, **kwargs})
    else:
        return RemoteEmbeddings(**{**config, **kwargs})


# 向后兼容别名
SiliconFlowEmbeddings = RemoteEmbeddings


if __name__ == "__main__":
    import sys
    
    # 测试远程 Embedding
    print("=" * 60)
    print("测试远程 Embedding API")
    print("=" * 60)
    
    api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        print("请设置 EMBEDDING_API_KEY 或 SILICONFLOW_API_KEY 环境变量")
        sys.exit(1)
    
    embedding = RemoteEmbeddings(
        provider="siliconflow",
        api_key=api_key,
        model="BAAI/bge-m3"
    )
    
    # 测试单个查询
    query = "这是一个测试句子"
    print(f"\n查询: {query}")
    
    result = embedding.embed_query(query)
    print(f"向量维度: {len(result)}")
    print(f"前5个值: {result[:5]}")
    
    # 测试批量嵌入
    docs = ["文档1的内容", "文档2的内容", "文档3的内容"]
    print(f"\n批量嵌入 {len(docs)} 个文档...")
    
    results = embedding.embed_documents(docs)
    print(f"返回向量数: {len(results)}")
    print(f"每个向量维度: {len(results[0])}")
