"""
重排序模块
支持远程 API Reranker 和本地模型
"""

import os
import requests
from typing import List, Tuple, Dict, Any
from abc import ABC, abstractmethod
from langchain_core.documents import Document


class BaseReranker(ABC):
    """
    Reranker 基类
    
    定义统一的 Reranker 接口
    """
    
    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        """对文档进行重排序"""
        pass


class RemoteReranker(BaseReranker):
    """
    远程 Reranker API
    
    支持 OpenAI 兼容的 Reranker 接口，包括：
    - 硅基流动 (SiliconFlow)
    - 其他 OpenAI 兼容接口
    
    支持的模型:
    - BAAI/bge-reranker-v2-m3
    - netease-youdao/bce-reranker-base_v1
    
    使用示例:
        reranker = RemoteReranker(
            provider="siliconflow",
            api_key="your-api-key",
            model="BAAI/bge-reranker-v2-m3"
        )
        
        # 重排序文档
        docs = [Document(page_content="..."), ...]
        ranked_docs = reranker.rerank(
            query="用户查询",
            documents=docs,
            top_k=5
        )
    """
    
    def __init__(
        self,
        provider: str = "siliconflow",
        api_key: str = None,
        model: str = None,
        base_url: str = None,
        **kwargs
    ):
        """
        初始化 Reranker
        
        Args:
            provider: 供应商 (siliconflow)
            api_key: API Key
            model: Reranker 模型名称
            base_url: API 基础 URL
        """
        self.provider = provider
        self.api_key = api_key or self._get_api_key_from_env(provider)
        self.model = model or self._get_default_model(provider)
        self.base_url = (base_url or self._get_default_base_url(provider)).rstrip('/')
        self.rerank_url = f"{self.base_url}/rerank"
        
        if not self.api_key:
            raise ValueError(f"请提供 api_key 或设置 {provider.upper()}_API_KEY / RERANKER_API_KEY 环境变量")
    
    def _get_api_key_from_env(self, provider: str) -> str:
        """从环境变量获取 API Key"""
        key = os.getenv("RERANKER_API_KEY")
        if key:
            return key
        # 向后兼容
        if provider == "siliconflow":
            return os.getenv("SILICONFLOW_API_KEY", "")
        return ""
    
    def _get_default_model(self, provider: str) -> str:
        """获取默认模型"""
        defaults = {
            "siliconflow": "BAAI/bge-reranker-v2-m3"
        }
        return defaults.get(provider, "BAAI/bge-reranker-v2-m3")
    
    def _get_default_base_url(self, provider: str) -> str:
        """获取默认 Base URL"""
        defaults = {
            "siliconflow": "https://api.siliconflow.cn/v1"
        }
        return defaults.get(provider, "https://api.siliconflow.cn/v1")
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5,
        return_scores: bool = True
    ) -> List[Tuple[Document, float]]:
        """
        对文档进行重排序
        
        Args:
            query: 用户查询
            documents: 待重排序的文档列表
            top_k: 返回前 K 个结果
            return_scores: 是否返回分数
        
        Returns:
            [(Document, score), ...] 按相关性排序
        """
        if not documents:
            return []
        
        # 提取文档文本
        texts = [doc.page_content for doc in documents]
        
        try:
            # 调用 Reranker API
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "query": query,
                "documents": texts,
                "top_n": min(top_k, len(texts)),
                "return_documents": False  # 只返回索引和分数
            }
            
            response = requests.post(
                self.rerank_url,
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            
            data = response.json()
            
            # 解析结果
            results = []
            for item in data.get("results", []):
                doc_index = item.get("index", 0)
                score = item.get("relevance_score", 0.0)
                if 0 <= doc_index < len(documents):
                    results.append((documents[doc_index], float(score)))
            
            return results
            
        except Exception as e:
            print(f"Reranker API 调用失败: {e}")
            # 如果 API 调用失败，返回原始文档并给出警告
            return [(doc, 0.0) for doc in documents[:top_k]]
    
    def rerank_with_query_expansion(
        self,
        queries: List[str],
        documents: List[Document],
        top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        使用多个查询扩展进行重排序，然后融合结果
        
        Args:
            queries: 多个查询变体
            documents: 待重排序的文档列表
            top_k: 返回前 K 个结果
        
        Returns:
            [(Document, score), ...]
        """
        if not documents or not queries:
            return []
        
        # 对每个查询分别重排序
        all_results = []
        for query in queries:
            results = self.rerank(query, documents, top_k=len(documents))
            all_results.append(results)
        
        # 使用 RRF 融合结果
        from rag.rrf_fusion import RRFFusion
        return RRFFusion.fuse_rankings(all_results, top_k=top_k)


class LocalReranker(BaseReranker):
    """
    本地 Reranker 模型（使用 Transformers）
    
    适合需要离线运行的场景
    """
    
    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-reranker-v2-m3",
        device: str = None,
        use_fp16: bool = False
    ):
        """
        初始化本地 Reranker
        
        Args:
            model_name_or_path: 模型名称或路径
            device: 运行设备 (cpu/cuda)
            use_fp16: 是否使用半精度
        """
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError:
            raise ImportError("请安装 transformers 和 torch")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        if use_fp16 and device == "cuda":
            self.model = self.model.half()
        
        self.model = self.model.to(device)
        self.model.eval()
        
        self.need_activate = "bce" in model_name_or_path.lower()
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5,
        batch_size: int = 8,
        max_length: int = 512
    ) -> List[Tuple[Document, float]]:
        """
        对文档进行重排序
        
        Args:
            query: 用户查询
            documents: 待重排序的文档列表
            top_k: 返回前 K 个结果
            batch_size: 批处理大小
            max_length: 最大序列长度
        
        Returns:
            [(Document, score), ...] 按相关性排序
        """
        import torch
        
        if not documents:
            return []
        
        # 构建 query-doc 对
        sentence_pairs = [[query, doc.page_content] for doc in documents]
        
        all_scores = []
        
        with torch.no_grad():
            for i in range(0, len(sentence_pairs), batch_size):
                batch = sentence_pairs[i:i + batch_size]
                
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors='pt',
                    max_length=max_length
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                outputs = self.model(**inputs)
                logits = outputs.logits.view(-1).float()
                
                # BCE 模型需要 sigmoid，其他模型直接使用 logits
                if self.need_activate:
                    scores = torch.sigmoid(logits).cpu().numpy()
                else:
                    scores = logits.cpu().numpy()
                
                all_scores.extend(scores.tolist())
        
        # 按分数排序
        indexed_scores = list(enumerate(all_scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 返回前 K 个
        results = []
        for idx, score in indexed_scores[:top_k]:
            results.append((documents[idx], float(score)))
        
        return results


def get_reranker(
    provider: str = "remote",
    config: Dict[str, Any] = None,
    **kwargs
):
    """
    获取 Reranker 实例
    
    Args:
        provider: "remote" 或 "local"
        config: 配置字典
        **kwargs: 其他参数
    
    Returns:
        Reranker 实例
    """
    if config is None:
        from config import get_config
        config = get_config().get_reranker_config()
    
    if provider == "local":
        return LocalReranker(**{**config, **kwargs})
    else:
        return RemoteReranker(**{**config, **kwargs})


# 向后兼容别名
SiliconFlowReranker = RemoteReranker


if __name__ == "__main__":
    # 测试代码
    import sys
    
    api_key = os.getenv("RERANKER_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        print("请设置 RERANKER_API_KEY 或 SILICONFLOW_API_KEY 环境变量")
        sys.exit(1)
    
    print("=" * 60)
    print("测试远程 Reranker")
    print("=" * 60)
    
    reranker = RemoteReranker(
        provider="siliconflow",
        api_key=api_key,
        model="BAAI/bge-reranker-v2-m3"
    )
    
    # 创建测试文档
    test_docs = [
        Document(page_content="机器学习是人工智能的一个重要分支。"),
        Document(page_content="深度学习使用神经网络处理复杂数据。"),
        Document(page_content="Python 是一种流行的编程语言。"),
        Document(page_content="自然语言处理让计算机理解人类语言。"),
        Document(page_content="今天的天气很好，适合出去玩。")
    ]
    
    query = "什么是机器学习？"
    
    print(f"\n查询: {query}")
    print(f"原始文档顺序:")
    for i, doc in enumerate(test_docs):
        print(f"  {i+1}. {doc.page_content[:30]}...")
    
    print(f"\n重排序结果:")
    results = reranker.rerank(query, test_docs, top_k=3)
    
    for i, (doc, score) in enumerate(results, 1):
        print(f"  {i}. [分数: {score:.4f}] {doc.page_content[:30]}...")
