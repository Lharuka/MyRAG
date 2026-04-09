#!/usr/bin/env python
"""
RAG 命令行工具
支持文档入库、问答对话、知识库管理

配置优先级：
1. 命令行参数（最高优先级）
2. 环境变量
3. config.yaml 配置文件
4. 默认值（最低优先级）
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List

from config import get_config, reload_config
from core.document_processor import DocumentProcessor
from rag.rag_chain import RAGChain, AdvancedRAGChain
from core.embeddings import get_embedding
from core.vectorstore import ChromaVectorStore


def ingest_command(args):
    """文档入库命令"""
    print("=" * 60)
    print("📚 文档入库")
    print("=" * 60)
    
    # 加载配置
    config = get_config(args.config)
    config.update_from_args(args)
    
    # 检查路径
    path = Path(args.path)
    if not path.exists():
        print(f"❌ 错误: 路径不存在 {args.path}")
        return
    
    # 获取配置值
    embedding_model = config.get("models.embedding.model")
    persist_dir = config.get("vectorstore.persist_directory")
    collection = config.get("vectorstore.collection_name")
    chunk_size = config.get("document.chunk_size")
    chunk_overlap = config.get("document.chunk_overlap")
    enable_multi_vector = config.get("document.enable_multi_vector")
    smaller_chunk_size = config.get("document.smaller_chunk_size")
    
    # 初始化 Embedding
    print(f"\n📦 初始化 Embedding 模型: {embedding_model}")
    embedding = get_embedding(
        provider="remote",
        config={
            "provider": "siliconflow",
            "model": embedding_model
        }
    )
    
    # 初始化向量库
    print(f"💾 初始化向量库: {persist_dir}")
    vectorstore = ChromaVectorStore(
        embedding_function=embedding,
        persist_directory=persist_dir,
        collection_name=collection
    )
    
    # 初始化文档处理器
    processor = DocumentProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        smaller_chunk_size=smaller_chunk_size if enable_multi_vector else 0
    )
    
    # 处理文档
    print(f"\n📄 处理文档...")
    if path.is_file():
        docs = processor.process_file(path)
    else:
        docs = processor.process_directory(path)
    
    if not docs:
        print("❌ 没有提取到文档内容")
        return
    
    print(f"\n📝 共处理 {len(docs)} 个文档片段")
    
    # 存入向量库
    print(f"\n💾 存入向量库...")
    ids = vectorstore.add_docs(docs)
    
    print(f"✅ 成功入库 {len(ids)} 个文档")
    print(f"📊 当前知识库文档总数: {vectorstore.count()}")


def query_command(args):
    """RAG 查询命令"""
    # 加载配置
    config = get_config(args.config)
    config.update_from_args(args)
    
    # 验证 API Key
    if not config.validate_api_keys():
        return
    
    print("=" * 60)
    print("🔍 RAG 问答")
    print("=" * 60)
    
    # 获取配置值
    persist_dir = config.get("vectorstore.persist_directory")
    collection = config.get("vectorstore.collection_name")
    embedding_model = config.get("models.embedding.model")
    llm_model = config.get("models.llm.model")
    top_k = config.get("retrieval.top_k")
    rerank_k = config.get("retrieval.rerank_k")
    enable_multi_query = config.get("retrieval.enable_multi_query")
    enable_reranker = config.get("retrieval.enable_reranker")
    enable_hyde = config.get("advanced_rag.enable_hyde")
    enable_decomposition = config.get("advanced_rag.enable_query_decomposition")
    stream = config.get("chat.stream")
    use_history = config.get("chat.use_history")
    show_sources = config.get("chat.show_sources")
    
    # 覆盖命令行参数
    if hasattr(args, 'stream') and args.stream is not None:
        stream = args.stream
    if hasattr(args, 'use_history') and args.use_history:
        use_history = True
    if hasattr(args, 'show_sources') and args.show_sources:
        show_sources = True
    
    print(f"\n📦 初始化 RAG 流程链...")
    
    # 选择 RAG 类型
    if args.advanced or enable_hyde or enable_decomposition:
        rag = AdvancedRAGChain(
            persist_directory=persist_dir,
            collection_name=collection,
            embedding_model=embedding_model,
            llm_model=llm_model,
            enable_multi_query=enable_multi_query,
            enable_reranker=enable_reranker,
            enable_hyde=enable_hyde or args.hyde,
            enable_query_decomposition=enable_decomposition or args.enable_decomposition,
            retrieval_top_k=top_k,
            reranker_top_k=rerank_k
        )
    else:
        rag = RAGChain(
            persist_directory=persist_dir,
            collection_name=collection,
            embedding_model=embedding_model,
            llm_model=llm_model,
            enable_multi_query=enable_multi_query,
            enable_reranker=enable_reranker,
            retrieval_top_k=top_k,
            reranker_top_k=rerank_k
        )
    
    # 显示配置
    stats = rag.get_stats()
    print(f"   知识库: {stats['collection_name']}")
    print(f"   文档数: {stats['document_count']}")
    print(f"   多查询扩展: {'开启' if stats['enable_multi_query'] else '关闭'}")
    print(f"   重排序: {'开启' if stats['enable_reranker'] else '关闭'}")
    
    # 交互模式或单次查询
    if args.interactive:
        print("\n" + "=" * 60)
        print("🤖 进入交互模式 (输入 'quit' 或 'exit' 退出)")
        print("=" * 60)
        
        history = []
        
        while True:
            try:
                query = input("\n👤 用户: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ["quit", "exit", "q"]:
                    print("👋 再见!")
                    break
                
                if stream:
                    print("🤖 助手: ", end="", flush=True)
                    answer = ""
                    for chunk in rag.stream_query(query, history=history if use_history else None):
                        print(chunk, end="", flush=True)
                        answer += chunk
                    print("\n")
                    
                    # 流式模式下无法获取参考文档，需要单独检索
                    if show_sources:
                        retrieved_docs = rag.retrieve(query)
                        if retrieved_docs:
                            print("\n📚 参考文档:")
                            for i, (doc, score) in enumerate(retrieved_docs[:rerank_k], 1):
                                source = doc.metadata.get('source', 'Unknown')
                                print(f"   {i}. [{score:.4f}] {source}")
                                content = doc.page_content[:150].replace('\n', ' ')
                                print(f"      {content}...")
                else:
                    answer, docs = rag.query(query, history=history if use_history else None, return_docs=show_sources)
                    print(f"🤖 助手: {answer}\n")
                    
                    if show_sources and docs:
                        print("📚 参考文档:")
                        for i, (doc, score) in enumerate(docs[:rerank_k], 1):
                            source = doc.metadata.get('source', 'Unknown')
                            print(f"   {i}. [{score:.4f}] {source}")
                            content = doc.page_content[:150].replace('\n', ' ')
                            print(f"      {content}...")
                
                # 更新历史
                if use_history:
                    history.append(("user", query))
                    history.append(("assistant", answer))
                    # 限制历史长度
                    max_history = config.get("chat.max_history", 10)
                    if len(history) > max_history * 2:
                        history = history[-max_history * 2:]
                
            except KeyboardInterrupt:
                print("\n\n👋 再见!")
                break
            except Exception as e:
                print(f"❌ 错误: {e}")
    
    else:
        # 单次查询
        if not args.query:
            print("❌ 错误: 请提供查询内容 (--query) 或使用交互模式 (-i)")
            return
        
        print(f"\n👤 用户: {args.query}\n")
        
        if stream:
            print("🤖 助手: ", end="", flush=True)
            for chunk in rag.stream_query(args.query):
                print(chunk, end="", flush=True)
            print("\n")
        else:
            answer, docs = rag.query(args.query, return_docs=show_sources)
            print(f"🤖 助手: {answer}\n")
            
            if show_sources:
                print("📚 参考文档:")
                for i, (doc, score) in enumerate(docs[:rerank_k], 1):
                    source = doc.metadata.get('source', 'Unknown')
                    print(f"   {i}. [{score:.4f}] {source}")
                    content = doc.page_content[:150].replace('\n', ' ')
                    print(f"      {content}...")


def list_command(args):
    """列出知识库信息"""
    print("=" * 60)
    print("📊 知识库信息")
    print("=" * 60)
    
    # 加载配置
    config = get_config(args.config)
    persist_dir = config.get("vectorstore.persist_directory")
    
    # 获取所有集合
    import chromadb
    client = chromadb.PersistentClient(path=persist_dir)
    collections = client.list_collections()
    
    print(f"\n存储目录: {persist_dir}")
    print(f"集合数量: {len(collections)}")
    
    for collection in collections:
        collection_name = collection.name if hasattr(collection, 'name') else str(collection)
        try:
            coll = client.get_collection(collection_name)
            count = coll.count()
            print(f"\n  📁 {collection_name}")
            print(f"     文档数: {count}")
        except Exception as e:
            print(f"\n  📁 {collection_name}")
            print(f"     无法获取信息: {e}")


def delete_command(args):
    """删除知识库"""
    print("=" * 60)
    print("🗑️  删除知识库")
    print("=" * 60)
    
    # 加载配置
    config = get_config(args.config)
    persist_dir = config.get("vectorstore.persist_directory")
    
    confirm = input(f"确认删除知识库 '{args.collection}'? (yes/no): ")
    if confirm.lower() != "yes":
        print("已取消")
        return
    
    import chromadb
    client = chromadb.PersistentClient(path=persist_dir)
    
    try:
        client.delete_collection(args.collection)
        print(f"✅ 知识库 '{args.collection}' 已删除")
    except Exception as e:
        print(f"❌ 删除失败: {e}")


def config_command(args):
    """查看或编辑配置"""
    if args.edit:
        import subprocess
        editor = os.getenv('EDITOR', 'notepad')
        config_path = args.config if args.config else "config.yaml"
        subprocess.call([editor, config_path])
    else:
        config = get_config(args.config)
        config.print_config()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="RAG 命令行工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
配置优先级:
  1. 命令行参数
  2. 环境变量
  3. config.yaml 配置文件
  4. 默认值

使用示例:
  # 文档入库
  python rag_cli.py ingest --path ./docs --collection my_kb
  
  # 交互式问答
  python rag_cli.py query -i --collection my_kb
  
  # 高级 RAG（启用所有优化）
  python rag_cli.py query -i --advanced --hyde --reranker -k 10 --rerank-k 5
  
  # 使用自定义配置文件
  python rag_cli.py --config config.yaml query -i
  
  # 查看当前配置
  python rag_cli.py config
  
  # 编辑配置文件
  python rag_cli.py config --edit
        """
    )
    
    # 全局配置参数
    parser.add_argument("--config", "-c", default="config.yaml",
                       help="配置文件路径 (默认: config.yaml)")
    
    subparsers = parser.add_subparsers(dest="command", help="可用命令")
    
    # ingest 命令
    ingest_parser = subparsers.add_parser("ingest", help="文档入库")
    ingest_parser.add_argument("--path", required=True, help="文档路径（文件或目录）")
    ingest_parser.add_argument("--db", help="向量库存储目录")
    ingest_parser.add_argument("--collection", help="集合名称")
    ingest_parser.add_argument("--embedding-model", help="Embedding 模型")
    ingest_parser.add_argument("--chunk-size", type=int, help="切分大小")
    ingest_parser.add_argument("--chunk-overlap", type=int, help="重叠大小")
    ingest_parser.add_argument("--enable-multi-vector", action="store_true", help="启用多向量")
    ingest_parser.add_argument("--smaller-chunk-size", type=int, help="小片段大小")
    
    # query 命令
    query_parser = subparsers.add_parser("query", help="RAG 问答")
    query_parser.add_argument("--query", "-q", help="查询内容")
    query_parser.add_argument("--db", help="向量库存储目录")
    query_parser.add_argument("--collection", help="集合名称")
    query_parser.add_argument("--embedding-model", help="Embedding 模型")
    query_parser.add_argument("--llm-model", help="LLM 模型")
    query_parser.add_argument("--top-k", "-k", type=int, help="检索数量")
    query_parser.add_argument("--rerank-k", type=int, help="重排序后数量")
    query_parser.add_argument("--interactive", "-i", action="store_true", help="交互模式")
    query_parser.add_argument("--stream", action="store_true", help="流式输出")
    query_parser.add_argument("--no-stream", dest="stream", action="store_false", help="非流式输出")
    query_parser.add_argument("--enable-multi-query", dest="enable_multi_query", action="store_true", default=None, help="启用多查询扩展")
    query_parser.add_argument("--no-multi-query", dest="enable_multi_query", action="store_false", default=None, help="禁用多查询扩展")
    query_parser.add_argument("--enable-reranker", dest="enable_reranker", action="store_true", default=None, help="启用重排序")
    query_parser.add_argument("--no-reranker", dest="enable_reranker", action="store_false", default=None, help="禁用重排序")
    query_parser.add_argument("--show-sources", action="store_true", help="显示参考来源")
    query_parser.add_argument("--use-history", action="store_true", help="使用对话历史")
    
    # 高级 RAG 选项
    query_parser.add_argument("--advanced", action="store_true", help="使用高级 RAG 链")
    query_parser.add_argument("--hyde", action="store_true", help="启用 HyDE")
    query_parser.add_argument("--enable-decomposition", action="store_true", help="启用查询分解")
    
    # list 命令
    list_parser = subparsers.add_parser("list", help="列出知识库")
    list_parser.add_argument("--db", help="向量库存储目录")
    
    # delete 命令
    delete_parser = subparsers.add_parser("delete", help="删除知识库")
    delete_parser.add_argument("--collection", required=True, help="集合名称")
    
    # config 命令
    config_parser = subparsers.add_parser("config", help="查看或编辑配置")
    config_parser.add_argument("--edit", action="store_true", help="编辑配置文件")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # 执行命令
    if args.command == "ingest":
        ingest_command(args)
    elif args.command == "query":
        query_command(args)
    elif args.command == "list":
        list_command(args)
    elif args.command == "delete":
        delete_command(args)
    elif args.command == "config":
        config_command(args)


if __name__ == "__main__":
    main()
