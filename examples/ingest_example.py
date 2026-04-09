"""
文档入库示例
展示完整的流程：文档处理 -> Embedding -> 存入 Chroma
"""

import os
import sys
from pathlib import Path

# 导入我们的模块
from core.document_processor import DocumentProcessor
from core.embeddings import RemoteEmbeddings, get_embedding
from core.vectorstore import ChromaVectorStore


def ingest_documents(
    file_path: str,
    persist_directory: str = "./chroma_db",
    collection_name: str = "default",
    api_key: str = None,
    embedding_model: str = "BAAI/bge-m3",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    smaller_chunk_size: int = 0
):
    """
    将文档入库到 Chroma 向量库
    
    Args:
        file_path: 文档路径（文件或目录）
        persist_directory: Chroma 持久化目录
        collection_name: 集合名称
        api_key: 硅基流动 API Key
        embedding_model: Embedding 模型名称
        chunk_size: 文档切分大小
        chunk_overlap: 切分重叠大小
        smaller_chunk_size: 小片段大小（0表示不生成）
    
    Returns:
        存入的文档数量
    """
    print("=" * 60)
    print("🚀 开始文档入库流程")
    print("=" * 60)
    
    # 1. 初始化 Embedding
    print("\n📦 步骤 1: 初始化 Embedding")
    api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        raise ValueError("请提供 api_key 或设置 SILICONFLOW_API_KEY 环境变量")
    
    embedding = RemoteEmbeddings(
        api_key=api_key,
        model=embedding_model
    )
    print(f"   模型: {embedding_model}")
    
    # 2. 处理文档
    print("\n📄 步骤 2: 处理文档")
    processor = DocumentProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        smaller_chunk_size=smaller_chunk_size
    )
    
    if os.path.isfile(file_path):
        docs = processor.process_file(file_path)
    elif os.path.isdir(file_path):
        docs = processor.process_directory(file_path)
    else:
        raise FileNotFoundError(f"路径不存在: {file_path}")
    
    print(f"   共处理 {len(docs)} 个文档片段")
    
    # 3. 存入 Chroma
    print("\n💾 步骤 3: 存入 Chroma 向量库")
    store = ChromaVectorStore(
        embedding_function=embedding,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    
    # 检查是否已有同名文件
    print(f"   存储目录: {persist_directory}")
    print(f"   集合名称: {collection_name}")
    
    # 添加文档
    ids = store.add_docs(docs)
    print(f"   成功存入 {len(ids)} 个文档")
    print(f"   向量库总数: {store.count()}")
    
    print("\n✅ 文档入库完成!")
    print("=" * 60)
    
    return len(ids)


def search_documents(
    query: str,
    persist_directory: str = "./chroma_db",
    collection_name: str = "default",
    api_key: str = None,
    embedding_model: str = "BAAI/bge-m3",
    top_k: int = 5,
    score_threshold: float = 0.5
):
    """
    从 Chroma 向量库检索文档
    
    Args:
        query: 查询文本
        persist_directory: Chroma 持久化目录
        collection_name: 集合名称
        api_key: 硅基流动 API Key
        embedding_model: Embedding 模型名称
        top_k: 返回结果数量
        score_threshold: 相似度阈值
    
    Returns:
        [(Document, score), ...]
    """
    print("=" * 60)
    print("🔍 开始检索")
    print("=" * 60)
    
    # 初始化
    api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
    embedding = RemoteEmbeddings(
        api_key=api_key,
        model=embedding_model
    )
    
    store = ChromaVectorStore(
        embedding_function=embedding,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    
    print(f"\n查询: {query}")
    print(f"集合: {collection_name}")
    print(f"文档总数: {store.count()}")
    
    # 搜索
    results = store.search_docs(
        query=query,
        top_k=top_k,
        score_threshold=score_threshold
    )
    
    print(f"\n找到 {len(results)} 个相关文档:\n")
    for i, (doc, score) in enumerate(results, 1):
        print(f"{i}. [相似度: {score:.4f}]")
        print(f"   来源: {doc.metadata.get('source', 'N/A')}")
        content = doc.page_content[:200].replace('\n', ' ')
        print(f"   内容: {content}...")
        print()
    
    return results


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="文档入库和检索工具")
    parser.add_argument("command", choices=["ingest", "search"], help="命令: ingest(入库) / search(检索)")
    parser.add_argument("--path", help="文档路径（入库时使用）")
    parser.add_argument("--query", help="查询文本（检索时使用）")
    parser.add_argument("--db", default="./chroma_db", help="Chroma 存储目录")
    parser.add_argument("--collection", default="default", help="集合名称")
    parser.add_argument("--model", default="BAAI/bge-m3", help="Embedding 模型")
    parser.add_argument("--chunk-size", type=int, default=500, help="切分大小")
    parser.add_argument("--chunk-overlap", type=int, default=50, help="重叠大小")
    
    args = parser.parse_args()
    
    # 检查 API Key
    api_key = os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        print("❌ 请设置 SILICONFLOW_API_KEY 环境变量")
        print("   set SILICONFLOW_API_KEY=your-api-key")
        sys.exit(1)
    
    if args.command == "ingest":
        if not args.path:
            print("❌ 请提供 --path 参数指定文档路径")
            sys.exit(1)
        
        ingest_documents(
            file_path=args.path,
            persist_directory=args.db,
            collection_name=args.collection,
            api_key=api_key,
            embedding_model=args.model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap
        )
    
    elif args.command == "search":
        if not args.query:
            print("❌ 请提供 --query 参数指定查询内容")
            sys.exit(1)
        
        search_documents(
            query=args.query,
            persist_directory=args.db,
            collection_name=args.collection,
            api_key=api_key,
            embedding_model=args.model
        )


if __name__ == "__main__":
    # 使用示例
    
    # 方式 1: 直接运行示例
    # 设置环境变量后取消下面注释运行
    
    # ingest_documents(
    #     file_path="./Attention Is All You Need.pdf",
    #     persist_directory="./chroma_db",
    #     collection_name="my_docs",
    #     embedding_model="BAAI/bge-m3",
    #     chunk_size=500,
    #     chunk_overlap=50
    # )
    
    # 方式 2: 命令行
    # python ingest_example.py ingest --path ./docs --collection my_docs
    # python ingest_example.py search --query "查询内容" --collection my_docs
    
    main()
