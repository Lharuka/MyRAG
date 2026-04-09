"""
快速开始演示
展示完整的文档处理 + 入库 + 检索流程
"""

import os
import sys

# 检查 API Key
api_key = os.getenv("SILICONFLOW_API_KEY")
if not api_key:
    print("❌ 请先设置 SILICONFLOW_API_KEY 环境变量")
    print("   set SILICONFLOW_API_KEY=your-api-key")
    print("\n获取 API Key: https://siliconflow.cn/")
    sys.exit(1)

print("=" * 60)
print("🚀 MyRAG 快速开始")
print("=" * 60)

# 1. 导入模块
print("\n📦 导入模块...")
from core.document_processor import DocumentProcessor
from core.embeddings import RemoteEmbeddings
from core.vectorstore import ChromaVectorStore
from langchain_core.documents import Document

# 2. 创建示例文档
print("\n📝 创建示例文档...")
sample_text = """
自然语言处理（NLP）是人工智能领域的重要分支。
它研究如何让计算机理解和生成人类语言。

NLP 的主要应用包括：
1. 机器翻译：将一种语言自动翻译成另一种语言
2. 情感分析：识别文本中的情感倾向
3. 问答系统：自动回答用户的问题
4. 文本摘要：自动生成文档摘要

近年来，随着深度学习的发展，NLP 技术取得了巨大进步。
大型语言模型如 GPT、BERT 等在多个任务上取得了突破性成果。

深度学习是机器学习的一个子集，使用神经网络来处理复杂的数据模式。
卷积神经网络（CNN）在图像处理领域表现出色。
循环神经网络（RNN）适合处理序列数据。
Transformer 架构则成为了现代 NLP 的基础。
"""

doc = Document(page_content=sample_text, metadata={"source": "sample.txt"})

# 3. 处理文档
print("\n✂️ 切分文档...")
processor = DocumentProcessor(chunk_size=200, chunk_overlap=30)
chunks = processor.split_documents([doc])
print(f"   切分为 {len(chunks)} 个 chunks")

# 4. 初始化 Embedding
print("\n🧠 初始化 Embedding (硅基流动 API)...")
embedding = RemoteEmbeddings(
    api_key=api_key,
    model="BAAI/bge-m3"
)
print(f"   模型: BAAI/bge-m3")

# 5. 存入 Chroma
print("\n💾 存入 Chroma 向量库...")
store = ChromaVectorStore(
    embedding_function=embedding,
    persist_directory="./demo_db",
    collection_name="demo"
)

# 清空旧数据
store.clear()

# 添加文档
ids = store.add_docs(chunks)
print(f"   已存入 {len(ids)} 个文档")

# 6. 检索测试
print("\n" + "=" * 60)
print("🔍 检索测试")
print("=" * 60)

test_queries = [
    "NLP 有哪些应用？",
    "什么是深度学习？",
    "Transformer 是什么？"
]

for query in test_queries:
    print(f"\n问题: {query}")
    print("-" * 40)
    
    results = store.search_docs(query, top_k=2)
    
    for i, (doc, score) in enumerate(results, 1):
        content = doc.page_content[:80].replace('\n', ' ')
        print(f"{i}. [{score:.4f}] {content}...")

print("\n" + "=" * 60)
print("✅ 演示完成!")
print("=" * 60)
print(f"\n数据已保存在: ./demo_db")
print("\n你可以继续:")
print("  1. 处理自己的文档: python ingest_example.py ingest --path your_doc.pdf")
print("  2. 进行检索: python ingest_example.py search --query '你的问题'")
