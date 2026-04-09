"""
向量数据库模块
支持 Chroma 向量数据库
"""

import os
import uuid
import hashlib
from typing import List, Optional, Dict, Any
from pathlib import Path
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def md5_encryption(data: str) -> str:
    """MD5 加密"""
    md5 = hashlib.md5()
    md5.update(data.encode('utf-8'))
    return md5.hexdigest()


class ChromaVectorStore:
    """
    Chroma 向量数据库封装
    
    功能:
    - 文档的增删改查
    - 相似度搜索
    - 元数据过滤
    - 持久化存储
    
    使用示例:
        # 创建向量库
        store = ChromaVectorStore(
            persist_directory="./chroma_db",
            collection_name="my_docs",
            embedding_function=embedding
        )
        
        # 添加文档
        store.add_docs(docs)
        
        # 搜索
        results = store.search_docs("查询", top_k=5)
    """
    
    def __init__(
        self,
        embedding_function: Embeddings,
        persist_directory: str = "./chroma_db",
        collection_name: str = "default",
        **kwargs
    ):
        """
        初始化 Chroma 向量库
        
        Args:
            embedding_function: Embedding 函数
            persist_directory: 持久化目录
            collection_name: 集合名称
        """
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("请安装 chromadb: pip install chromadb")
        
        self.embedding_function = embedding_function
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # 确保目录存在
        os.makedirs(persist_directory, exist_ok=True)
        
        # 创建 Chroma 客户端 (新版使用 PersistentClient)
        try:
            self.client = chromadb.PersistentClient(
                path=persist_directory
            )
        except AttributeError:
            # 兼容旧版本
            self.client = chromadb.Client(
                Settings(
                    persist_directory=persist_directory,
                    anonymized_telemetry=False
                )
            )
        
        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
        )
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """获取文本的嵌入向量"""
        return self.embedding_function.embed_documents(texts)
    
    def add_docs(
        self,
        docs: List[Document],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        添加文档到向量库
        
        Args:
            docs: 文档列表
            ids: 文档 ID 列表，默认自动生成
        
        Returns:
            文档 ID 列表
        """
        if not docs:
            return []
        
        # 生成 IDs
        if ids is None:
            ids = [doc.metadata.get("id", str(uuid.uuid4())) for doc in docs]
        
        # 准备数据
        texts = [doc.page_content for doc in docs]
        embeddings = self._get_embeddings(texts)
        
        metadatas = []
        for doc in docs:
            # 确保元数据可序列化
            meta = {
                k: str(v) if v is not None else ""
                for k, v in doc.metadata.items()
            }
            metadatas.append(meta)
        
        # 批量添加到 Chroma
        batch_size = 100
        for i in range(0, len(docs), batch_size):
            end_idx = min(i + batch_size, len(docs))
            self.collection.add(
                ids=ids[i:end_idx],
                documents=texts[i:end_idx],
                embeddings=embeddings[i:end_idx],
                metadatas=metadatas[i:end_idx]
            )
        
        # 持久化
        self._persist()
        
        return ids
    
    def update_docs(
        self,
        docs: List[Document],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        更新文档（先删除再添加）
        
        Args:
            docs: 文档列表
            ids: 文档 ID 列表
        
        Returns:
            文档 ID 列表
        """
        if ids is None:
            ids = [doc.metadata.get("id", str(uuid.uuid4())) for doc in docs]
        
        # 先删除已存在的
        self.collection.delete(ids=ids)
        
        # 重新添加
        return self.add_docs(docs, ids)
    
    def delete_docs(self, ids: List[str]) -> None:
        """
        删除文档
        
        Args:
            ids: 文档 ID 列表
        """
        if ids:
            self.collection.delete(ids=ids)
            self._persist()
    
    def delete_by_filter(self, where: Dict[str, Any]) -> None:
        """
        按条件删除文档
        
        Args:
            where: 过滤条件，如 {"filename": "doc.pdf"}
        """
        self.collection.delete(where=where)
        self._persist()
    
    def search_docs(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple]:
        """
        搜索相似文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            score_threshold: 相似度阈值 (0-1，越小越相似)
            filter: 元数据过滤条件
        
        Returns:
            [(Document, score), ...] 按相似度排序
        """
        # 获取查询向量
        query_embedding = self.embedding_function.embed_query(query)
        
        # 搜索
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # 解析结果
        documents = []
        for i in range(len(results["ids"][0])):
            doc_id = results["ids"][0][i]
            content = results["documents"][0][i]
            metadata = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            
            # Chroma 返回的是距离 (0-2, cosine 距离)
            # 转换为相似度分数 (0-1, 越大越相似)
            score = 1 - distance / 2
            
            # 阈值过滤
            if score_threshold is not None and score < score_threshold:
                continue
            
            doc = Document(page_content=content, metadata=metadata)
            doc.metadata["id"] = doc_id
            documents.append((doc, score))
        
        return documents
    
    def get_by_ids(self, ids: List[str]) -> List[Document]:
        """
        根据 ID 获取文档
        
        Args:
            ids: 文档 ID 列表
        
        Returns:
            文档列表
        """
        results = self.collection.get(
            ids=ids,
            include=["documents", "metadatas"]
        )
        
        documents = []
        for i, doc_id in enumerate(results["ids"]):
            doc = Document(
                page_content=results["documents"][i],
                metadata=results["metadatas"][i]
            )
            doc.metadata["id"] = doc_id
            documents.append(doc)
        
        return documents
    
    def clear(self) -> None:
        """清空集合"""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def count(self) -> int:
        """获取文档数量"""
        return self.collection.count()
    
    def _persist(self) -> None:
        """持久化数据"""
        # PersistentClient 自动持久化
        # 旧版本需要手动调用: self.client.persist()
        try:
            if hasattr(self.client, 'persist'):
                self.client.persist()
        except:
            pass


if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("测试 Chroma Vector Store")
    print("=" * 60)
    
    # 创建测试用的 Embedding（使用假的）
    class MockEmbedding(Embeddings):
        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            import random
            return [[random.random() for _ in range(128)] for _ in texts]
        
        def embed_query(self, text: str) -> List[float]:
            import random
            return [random.random() for _ in range(128)]
    
    embedding = MockEmbedding()
    
    # 创建向量库
    store = ChromaVectorStore(
        embedding_function=embedding,
        persist_directory="./test_chroma_db",
        collection_name="test"
    )
    
    # 添加测试文档
    test_docs = [
        Document(page_content="这是第一个测试文档", metadata={"source": "test1"}),
        Document(page_content="这是第二个测试文档", metadata={"source": "test2"}),
        Document(page_content="这是第三个测试文档", metadata={"source": "test3"}),
    ]
    
    print("\n添加文档...")
    ids = store.add_docs(test_docs)
    print(f"添加完成，共 {len(ids)} 个文档")
    print(f"当前总数: {store.count()}")
    
    # 搜索测试
    print("\n搜索测试...")
    results = store.search_docs("测试", top_k=3)
    for doc, score in results:
        print(f"  相似度: {score:.4f}, 内容: {doc.page_content}")
    
    # 清理
    print("\n清空集合...")
    store.clear()
    print(f"当前总数: {store.count()}")
    
    print("\n测试完成!")
