"""
多向量策略模块
支持生成小片段和文本摘要
"""

import uuid
from typing import List, Optional, Callable
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_smaller_chunks(
    documents: List[Document],
    smaller_chunk_size: int = 200,
    chunk_overlap: int = 0
) -> List[Document]:
    """
    将文档切分成更小的片段（small-to-big 策略）
    
    用途：提高检索精度，小片段更容易匹配查询，
         但返回给 LLM 的是完整的父文档
    
    Args:
        documents: 原始文档列表
        smaller_chunk_size: 小片段的大小
        chunk_overlap: 小片段之间的重叠
    
    Returns:
        小片段文档列表，每个包含 parent_id 指向父文档
    """
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=smaller_chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    small_docs = []
    for doc in documents:
        parent_id = doc.metadata.get('id') or str(uuid.uuid4())
        
        # 切分文档
        sub_docs = child_splitter.split_documents([doc])
        
        for sub_doc in sub_docs:
            sub_doc.metadata['parent_id'] = parent_id
            sub_doc.metadata['id'] = str(uuid.uuid4())
            sub_doc.metadata['multi_vector_type'] = 'small_chunk'
            small_docs.append(sub_doc)
    
    return small_docs


def generate_text_summaries(
    documents: List[Document],
    llm_func: Optional[Callable[[str], str]] = None
) -> List[Document]:
    """
    为文档生成摘要
    
    用途：摘要作为额外的检索入口，提高语义匹配能力
    
    Args:
        documents: 原始文档列表
        llm_func: 摘要生成函数，接收文本返回摘要
    
    Returns:
        摘要文档列表
    """
    summary_docs = []
    
    TEXT_SUMMARY_TEMPLATE = """请对以下文本进行简洁的摘要，保留关键信息：

{text}

摘要："""
    
    for doc in documents:
        parent_id = doc.metadata.get('id')
        
        if llm_func:
            # 使用提供的 LLM 生成摘要
            prompt = TEXT_SUMMARY_TEMPLATE.format(text=doc.page_content[:2000])
            summary = llm_func(prompt)
        else:
            # 简单的提取式摘要（取前几句）
            sentences = doc.page_content.split('。')[:3]
            summary = '。'.join(sentences) + '。' if sentences else doc.page_content[:200]
        
        summary_doc = Document(
            page_content=summary,
            metadata={
                'id': str(uuid.uuid4()),
                'parent_id': parent_id,
                'multi_vector_type': 'summary'
            }
        )
        summary_docs.append(summary_doc)
    
    return summary_docs


def generate_multi_vectors(
    documents: List[Document],
    smaller_chunk_size: int = 0,
    enable_summary: bool = False,
    llm_func: Optional[Callable[[str], str]] = None
) -> List[Document]:
    """
    生成多向量文档集合
    
    Args:
        documents: 原始文档列表
        smaller_chunk_size: 小片段大小（0 表示不生成）
        enable_summary: 是否生成摘要
        llm_func: 摘要生成函数
    
    Returns:
        包含原始文档、小片段、摘要的完整列表
    """
    result = list(documents)  # 原始文档
    
    # 生成小片段
    if smaller_chunk_size > 0:
        small_chunks = split_smaller_chunks(documents, smaller_chunk_size)
        result.extend(small_chunks)
        print(f"生成了 {len(small_chunks)} 个小片段")
    
    # 生成摘要
    if enable_summary:
        summaries = generate_text_summaries(documents, llm_func)
        result.extend(summaries)
        print(f"生成了 {len(summaries)} 个摘要")
    
    return result


def retrieve_parent_documents(
    retrieved_docs: List[Document],
    all_documents: List[Document]
) -> List[Document]:
    """
    将小片段映射回父文档
    
    Args:
        retrieved_docs: 检索到的文档（可能是小片段或摘要）
        all_documents: 所有原始文档的列表
    
    Returns:
        对应的父文档列表（去重）
    """
    parent_map = {doc.metadata.get('id'): doc for doc in all_documents}
    
    parent_docs = []
    seen_ids = set()
    
    for doc in retrieved_docs:
        parent_id = doc.metadata.get('parent_id')
        
        if parent_id and parent_id in parent_map:
            if parent_id not in seen_ids:
                parent_docs.append(parent_map[parent_id])
                seen_ids.add(parent_id)
        else:
            # 本身就是父文档
            doc_id = doc.metadata.get('id')
            if doc_id not in seen_ids:
                parent_docs.append(doc)
                seen_ids.add(doc_id)
    
    return parent_docs


if __name__ == "__main__":
    # 测试代码
    test_docs = [
        Document(
            page_content="自然语言处理是人工智能的重要分支。它研究如何让计算机理解和生成人类语言。应用包括机器翻译、情感分析等。",
            metadata={'id': 'doc1'}
        ),
        Document(
            page_content="深度学习在图像识别领域取得了巨大成功。卷积神经网络是主要的模型架构。",
            metadata={'id': 'doc2'}
        )
    ]
    
    print("=" * 60)
    print("测试多向量策略")
    print("=" * 60)
    
    # 生成多向量
    multi_docs = generate_multi_vectors(
        test_docs,
        smaller_chunk_size=50,
        enable_summary=False
    )
    
    print(f"\n总共生成了 {len(multi_docs)} 个文档:")
    for i, doc in enumerate(multi_docs):
        doc_type = doc.metadata.get('multi_vector_type', 'original')
        doc_id = doc.metadata.get('id', 'N/A')
        parent_id = doc.metadata.get('parent_id', 'N/A')
        
        print(f"\n{i+1}. 类型: {doc_type}, ID: {doc_id}")
        if parent_id != 'N/A':
            print(f"   父文档: {parent_id}")
        print(f"   内容: {doc.page_content[:50]}...")
