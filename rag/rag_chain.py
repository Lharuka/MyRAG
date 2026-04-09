"""
RAG 流程链
整合检索、重排序、生成等模块，提供完整的 RAG 流程
"""

import os
from typing import List, Tuple, Dict, Any, Optional, Iterator
from langchain_core.documents import Document

# 导入各模块
from core.vectorstore import ChromaVectorStore
from core.embeddings import RemoteEmbeddings, get_embedding
from rag.llm_generator import RemoteLLM, RAGGenerator
from rag.reranker import RemoteReranker, get_reranker
from rag.query_expansion import QueryExpansion
from rag.rrf_fusion import RRFFusion


class RAGChain:
    """
    RAG 流程链
    
    完整的 RAG 流程:
    1. 查询扩展（可选）
    2. 向量检索
    3. 重排序（可选）
    4. LLM 生成回答
    
    使用示例:
        rag = RAGChain(
            persist_directory="./chroma_db",
            collection_name="my_docs"
        )
        
        # 非流式回答
        answer = rag.query("什么是RAG？")
        
        # 流式回答
        for chunk in rag.stream_query("什么是RAG？"):
            print(chunk, end="")
    """
    
    def __init__(
        self,
        # 向量库配置
        persist_directory: str = "./chroma_db",
        collection_name: str = "default",
        # Embedding 配置
        embedding_model: str = "BAAI/bge-m3",
        embedding_api_key: str = None,
        # LLM 配置
        llm_model: str = "kimi-k2.5",
        llm_api_key: str = None,
        # Reranker 配置
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        reranker_api_key: str = None,
        # 流程控制
        enable_multi_query: bool = True,
        num_multi_queries: int = 3,
        enable_reranker: bool = True,
        reranker_top_k: int = 5,
        retrieval_top_k: int = 10,
        score_threshold: float = 0.5
    ):
        """
        初始化 RAG 流程链
        
        Args:
            persist_directory: Chroma 存储目录
            collection_name: 集合名称
            embedding_model: Embedding 模型
            embedding_api_key: 硅基流动 API Key
            llm_model: LLM 模型
            llm_api_key: LLM API Key
            reranker_model: Reranker 模型
            reranker_api_key: Reranker API Key（默认使用硅基流动）
            enable_multi_query: 是否启用多查询扩展
            num_multi_queries: 生成的查询数量
            enable_reranker: 是否启用重排序
            reranker_top_k: 重排序后返回的文档数
            retrieval_top_k: 检索返回的文档数
            score_threshold: 相似度阈值
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.enable_multi_query = enable_multi_query
        self.num_multi_queries = num_multi_queries
        self.enable_reranker = enable_reranker
        self.reranker_top_k = reranker_top_k
        self.retrieval_top_k = retrieval_top_k
        self.score_threshold = score_threshold
        
        # 初始化 Embedding
        embedding_api_key = embedding_api_key or os.getenv("EMBEDDING_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
        self.embedding = get_embedding(
            provider="remote",
            config={
                "provider": "siliconflow",
                "api_key": embedding_api_key,
                "model": embedding_model
            }
        )
        
        # 初始化向量库
        self.vectorstore = ChromaVectorStore(
            embedding_function=self.embedding,
            persist_directory=persist_directory,
            collection_name=collection_name
        )
        
        # 初始化 LLM
        llm_api_key = llm_api_key or os.getenv("LLM_API_KEY") or os.getenv("MOONSHOT_API_KEY")
        self.llm = RemoteLLM(
            provider="moonshot",
            api_key=llm_api_key,
            model=llm_model
        )
        
        # 初始化生成器
        self.generator = RAGGenerator(llm=self.llm)
        
        # 初始化查询扩展器
        if self.enable_multi_query:
            self.query_expansion = QueryExpansion(llm_client=self.llm)
        
        # 初始化 Reranker
        if self.enable_reranker:
            reranker_api_key = reranker_api_key or os.getenv("RERANKER_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
            self.reranker = RemoteReranker(
                provider="siliconflow",
                api_key=reranker_api_key,
                model=reranker_model
            )
    
    def _retrieve(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Tuple[Document, float]]:
        """
        执行向量检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            [(Document, score), ...]
        """
        return self.vectorstore.search_docs(
            query=query,
            top_k=top_k,
            score_threshold=self.score_threshold
        )
    
    def _multi_query_retrieve(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Tuple[Document, float]]:
        """
        使用多查询扩展进行检索
        
        Args:
            query: 原始查询
            top_k: 返回结果数量
        
        Returns:
            [(Document, score), ...]
        """
        # 生成多个查询变体
        queries = self.query_expansion.generate_multi_queries(
            query,
            num_queries=self.num_multi_queries
        )
        
        print(f"  查询扩展: {queries}")
        
        # 对每个查询进行检索
        all_results = []
        for q in queries:
            results = self._retrieve(q, top_k=top_k)
            if results:
                all_results.append(results)
        
        if not all_results:
            return []
        
        # 使用 RRF 融合结果
        return RRFFusion.fuse_rankings(all_results, top_k=top_k)
    
    def _rerank(
        self,
        query: str,
        documents: List[Tuple[Document, float]]
    ) -> List[Tuple[Document, float]]:
        """
        对检索结果进行重排序
        
        Args:
            query: 查询文本
            documents: 检索到的文档列表
        
        Returns:
            [(Document, score), ...]
        """
        docs = [doc for doc, _ in documents]
        return self.reranker.rerank(query, docs, top_k=self.reranker_top_k)
    
    def retrieve(
        self,
        query: str
    ) -> List[Tuple[Document, float]]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
        
        Returns:
            [(Document, score), ...]
        """
        print(f"🔍 正在检索: {query}")
        
        # 多查询扩展检索
        if self.enable_multi_query:
            results = self._multi_query_retrieve(query, top_k=self.retrieval_top_k)
        else:
            results = self._retrieve(query, top_k=self.retrieval_top_k)
        
        print(f"   检索到 {len(results)} 个文档")
        
        # 重排序
        if self.enable_reranker and results:
            print(f"   正在进行重排序...")
            results = self._rerank(query, results)
            print(f"   重排序完成")
        
        return results
    
    def query(
        self,
        query: str,
        history: List[Tuple[str, str]] = None,
        return_docs: bool = False
    ) -> str:
        """
        执行 RAG 查询（非流式）
        
        Args:
            query: 用户查询
            history: 历史对话 [(role, content), ...]
            return_docs: 是否返回检索到的文档
        
        Returns:
            生成的回答，如果 return_docs=True 返回 (answer, docs)
        """
        # 检索文档
        retrieved_docs = self.retrieve(query)
        
        if not retrieved_docs:
            answer = "抱歉，我没有找到相关的信息来回答您的问题。"
            if return_docs:
                return answer, []
            return answer
        
        # 提取文档内容
        doc_contents = [doc.page_content for doc, _ in retrieved_docs]
        
        print(f"🤖 正在生成回答...")
        
        # 生成回答
        answer = self.generator.generate(
            query=query,
            documents=doc_contents,
            history=history
        )
        
        if return_docs:
            return answer, retrieved_docs
        return answer
    
    def stream_query(
        self,
        query: str,
        history: List[Tuple[str, str]] = None
    ) -> Iterator[str]:
        """
        执行 RAG 查询（流式）
        
        Args:
            query: 用户查询
            history: 历史对话
        
        Yields:
            生成的文本片段
        """
        # 检索文档
        retrieved_docs = self.retrieve(query)
        
        if not retrieved_docs:
            yield "抱歉，我没有找到相关的信息来回答您的问题。"
            return
        
        # 提取文档内容
        doc_contents = [doc.page_content for doc, _ in retrieved_docs]
        
        print(f"🤖 正在生成回答...\n")
        print("=" * 60)
        
        # 流式生成
        yield from self.generator.stream_generate(
            query=query,
            documents=doc_contents,
            history=history
        )
        
        print("\n" + "=" * 60)
    
    def chat(
        self,
        query: str,
        history: List[Tuple[str, str]] = None,
        stream: bool = True
    ):
        """
        对话接口
        
        Args:
            query: 用户查询
            history: 历史对话
            stream: 是否流式输出
        """
        if stream:
            print(f"\n👤 用户: {query}\n")
            print("🤖 助手: ", end="", flush=True)
            for chunk in self.stream_query(query, history):
                print(chunk, end="", flush=True)
            print("\n")
        else:
            answer = self.query(query, history)
            print(f"\n👤 用户: {query}")
            print(f"🤖 助手: {answer}\n")
    
    def add_documents(
        self,
        documents: List[Document]
    ) -> List[str]:
        """
        添加文档到知识库
        
        Args:
            documents: 文档列表
        
        Returns:
            文档 ID 列表
        """
        return self.vectorstore.add_docs(documents)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        return {
            "collection_name": self.collection_name,
            "persist_directory": self.persist_directory,
            "document_count": self.vectorstore.count(),
            "enable_multi_query": self.enable_multi_query,
            "enable_reranker": self.enable_reranker
        }


class AdvancedRAGChain(RAGChain):
    """
    高级 RAG 流程链
    
    支持更多高级功能:
    - HyDE (Hypothetical Document Embeddings)
    - 查询分解
    - 多路召回融合
    """
    
    def __init__(
        self,
        enable_hyde: bool = False,
        enable_query_decomposition: bool = False,
        **kwargs
    ):
        """
        初始化高级 RAG 流程链
        
        Args:
            enable_hyde: 是否启用 HyDE
            enable_query_decomposition: 是否启用查询分解
            **kwargs: 传递给父类的参数
        """
        super().__init__(**kwargs)
        self.enable_hyde = enable_hyde
        self.enable_query_decomposition = enable_query_decomposition
    
    def retrieve_with_hyde(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Tuple[Document, float]]:
        """
        使用 HyDE 进行检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            [(Document, score), ...]
        """
        # 生成假设文档
        hyde_doc = self.query_expansion.generate_hyde_document(query)
        print(f"  HyDE 文档: {hyde_doc[:100]}...")
        
        # 使用假设文档进行检索
        return self._retrieve(hyde_doc, top_k=top_k)
    
    def retrieve_with_decomposition(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Tuple[Document, float]]:
        """
        使用查询分解进行检索
        
        将复杂查询分解为子查询，分别检索后融合结果
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            [(Document, score), ...]
        """
        # 分解查询
        sub_queries = self.query_expansion.decompose_query(query)
        print(f"  子查询: {sub_queries}")
        
        # 对每个子查询进行检索
        all_results = []
        for sub_q in sub_queries:
            results = self._retrieve(sub_q, top_k=top_k)
            if results:
                all_results.append(results)
        
        if not all_results:
            return []
        
        # 使用 RRF 融合结果
        return RRFFusion.fuse_rankings(all_results, top_k=top_k)
    
    def retrieve(
        self,
        query: str
    ) -> List[Tuple[Document, float]]:
        """
        高级检索（支持多种策略）
        """
        print(f"🔍 正在检索: {query}")
        
        # 查询分解
        if self.enable_query_decomposition:
            results = self.retrieve_with_decomposition(query, top_k=self.retrieval_top_k)
        # HyDE
        elif self.enable_hyde:
            results = self.retrieve_with_hyde(query, top_k=self.retrieval_top_k)
        # 多查询扩展
        elif self.enable_multi_query:
            results = self._multi_query_retrieve(query, top_k=self.retrieval_top_k)
        else:
            results = self._retrieve(query, top_k=self.retrieval_top_k)
        
        print(f"   检索到 {len(results)} 个文档")
        
        # 重排序
        if self.enable_reranker and results:
            print(f"   正在进行重排序...")
            results = self._rerank(query, results)
        
        return results


if __name__ == "__main__":
    # 测试代码
    import sys
    
    print("=" * 60)
    print("RAG 流程链测试")
    print("=" * 60)
    
    # 检查环境变量
    moonshot_key = os.getenv("MOONSHOT_API_KEY")
    siliconflow_key = os.getenv("SILICONFLOW_API_KEY")
    
    if not moonshot_key or not siliconflow_key:
        print("请设置 MOONSHOT_API_KEY 和 SILICONFLOW_API_KEY 环境变量")
        sys.exit(1)
    
    # 创建 RAG 流程链
    rag = RAGChain(
        persist_directory="./chroma_db",
        collection_name="my_docs",
        enable_multi_query=True,
        enable_reranker=True,
        retrieval_top_k=10,
        reranker_top_k=5
    )
    
    # 显示统计信息
    stats = rag.get_stats()
    print(f"\n知识库统计: {stats}\n")
    
    # 测试查询
    query = "什么是Transformer模型？"
    print(f"测试查询: {query}\n")
    
    answer, docs = rag.query(query, return_docs=True)
    
    print(f"\n回答:\n{answer}\n")
    print("参考文档:")
    for i, (doc, score) in enumerate(docs, 1):
        print(f"  {i}. [分数: {score:.4f}] {doc.page_content[:80]}...")
