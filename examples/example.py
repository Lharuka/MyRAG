"""
使用示例：展示如何使用文档处理模块
"""

from core.document_processor import DocumentProcessor
from core.text_splitter import ChineseRecursiveTextSplitter


def example_basic_usage():
    """基础使用示例"""
    print("=" * 60)
    print("示例 1: 基础文档处理")
    print("=" * 60)
    
    # 创建处理器
    processor = DocumentProcessor(
        chunk_size=300,
        chunk_overlap=30
    )
    
    # 处理文本内容（实际使用时替换为真实文件路径）
    sample_text = """
    人工智能（AI）是计算机科学的一个分支，致力于创造能够模拟人类智能的系统。
    
    机器学习是 AI 的核心技术之一。它使计算机能够从数据中学习，而无需明确编程。
    深度学习是机器学习的一个子集，使用神经网络来处理复杂的数据模式。
    
    自然语言处理（NLP）是另一个重要的 AI 领域。它使计算机能够理解、解释和生成人类语言。
    大型语言模型如 GPT-4 在 NLP 任务上取得了突破性进展。
    """
    
    # 模拟文档切分
    splitter = ChineseRecursiveTextSplitter(
        chunk_size=300,
        chunk_overlap=30
    )
    
    chunks = splitter.split_text(sample_text)
    
    print(f"\n原文长度: {len(sample_text)} 字符")
    print(f"切分后: {len(chunks)} 个 chunks\n")
    
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1} (长度: {len(chunk)}):")
        print("-" * 40)
        print(chunk)
        print()


def example_multi_vector():
    """多向量策略示例"""
    print("=" * 60)
    print("示例 2: 多向量策略")
    print("=" * 60)
    
    from langchain_core.documents import Document
    from multi_vector import generate_multi_vectors
    
    # 创建示例文档
    docs = [
        Document(
            page_content="""自然语言处理（NLP）是人工智能的重要分支。
            它研究如何让计算机理解和生成人类语言。
            主要应用包括机器翻译、情感分析、问答系统等。
            近年来，深度学习技术推动了 NLP 的快速发展。""",
            metadata={'id': 'doc1'}
        )
    ]
    
    print(f"原始文档数: {len(docs)}")
    print(f"原始文档长度: {len(docs[0].page_content)} 字符\n")
    
    # 生成多向量（小片段）
    multi_docs = generate_multi_vectors(
        docs,
        smaller_chunk_size=100,
        enable_summary=False
    )
    
    print(f"生成多向量后文档数: {len(multi_docs)}\n")
    
    for i, doc in enumerate(multi_docs):
        doc_type = doc.metadata.get('multi_vector_type', 'original')
        parent_id = doc.metadata.get('parent_id', 'N/A')
        
        print(f"文档 {i+1}:")
        print(f"  类型: {doc_type}")
        print(f"  父文档: {parent_id}")
        print(f"  长度: {len(doc.page_content)} 字符")
        print(f"  内容: {doc.page_content[:50]}...")
        print()


def example_file_processing():
    """文件处理示例（需要实际文件）"""
    print("=" * 60)
    print("示例 3: 文件处理")
    print("=" * 60)
    
    print("""
要使用文件处理功能，请准备测试文件，然后运行：

    from document_processor import DocumentProcessor
    
    processor = DocumentProcessor(
        chunk_size=500,
        chunk_overlap=50,
        smaller_chunk_size=200  # 可选：生成小片段
    )
    
    # 处理单个文件
    docs = processor.process_file("your_file.pdf")
    
    # 或处理整个目录
    docs = processor.process_directory("./your_docs")

支持的文件格式：
- PDF (.pdf)
- Word (.docx, .doc)
- 文本 (.txt, .md)
""")


def example_custom_splitter():
    """自定义切分器示例"""
    print("=" * 60)
    print("示例 4: 自定义切分器")
    print("=" * 60)
    
    # 使用自定义分隔符
    custom_splitter = ChineseRecursiveTextSplitter(
        chunk_size=200,
        chunk_overlap=20,
        separators=["\n\n", "\n", "。", "；", "，"]  # 自定义优先级
    )
    
    text = """
    第一段：这是第一个段落。包含多句话。用于测试切分效果。
    
    第二段：这是第二个段落。也有几句话。看看切分结果如何。
    
    第三段：最后一个段落。结束。
    """
    
    chunks = custom_splitter.split_text(text)
    
    print(f"使用自定义分隔符切分，生成 {len(chunks)} 个 chunks:\n")
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1}: {chunk[:50]}...")


if __name__ == "__main__":
    import sys
    
    # 运行所有示例
    examples = {
        '1': ('基础使用', example_basic_usage),
        '2': ('多向量策略', example_multi_vector),
        '3': ('文件处理', example_file_processing),
        '4': ('自定义切分器', example_custom_splitter),
        'all': ('所有示例', None)
    }
    
    if len(sys.argv) > 1 and sys.argv[1] in examples:
        choice = sys.argv[1]
    else:
        print("请选择要运行的示例:\n")
        for key, (name, _) in examples.items():
            print(f"  {key}. {name}")
        print("\n用法: python example.py <编号>")
        print("      python example.py all  # 运行所有")
        choice = 'all'
    
    if choice == 'all':
        for key, (name, func) in examples.items():
            if key != 'all' and func:
                print(f"\n{'#'*60}")
                func()
    else:
        examples[choice][1]()
