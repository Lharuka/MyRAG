"""
文档处理器主模块
整合加载、切分、多向量生成等功能
"""

import os
from typing import List, Optional, Union
from pathlib import Path
from langchain_core.documents import Document

from core.pdf_loader import CustomizedOcrPdfLoader
from core.doc_loader import CustomizedOcrDocLoader
from core.text_splitter import ChineseRecursiveTextSplitter, split_documents
from core.multi_vector import generate_multi_vectors


class DocumentProcessor:
    """
    文档处理器
    
    一站式文档处理：加载 -> 切分 -> 多向量生成
    
    使用示例：
        processor = DocumentProcessor(
            chunk_size=500,
            chunk_overlap=50,
            smaller_chunk_size=200,
            enable_summary=False
        )
        
        # 处理单个文件
        docs = processor.process_file("document.pdf")
        
        # 处理整个目录
        docs = processor.process_directory("./docs")
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        smaller_chunk_size: int = 0,
        enable_summary: bool = False,
        llm_func: Optional[callable] = None
    ):
        """
        初始化文档处理器
        
        Args:
            chunk_size: 基础块大小
            chunk_overlap: 块间重叠
            smaller_chunk_size: 小片段大小（0 表示不生成）
            enable_summary: 是否生成摘要
            llm_func: 摘要生成函数
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.smaller_chunk_size = smaller_chunk_size
        self.enable_summary = enable_summary
        self.llm_func = llm_func
        
        self.splitter = ChineseRecursiveTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    
    def load_file(self, file_path: Union[str, Path]) -> List[Document]:
        """
        加载单个文件
        
        Args:
            file_path: 文件路径
        
        Returns:
            文档列表
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        suffix = file_path.suffix.lower()
        
        if suffix == '.pdf':
            loader = CustomizedOcrPdfLoader(str(file_path))
        elif suffix in ['.docx', '.doc']:
            loader = CustomizedOcrDocLoader(str(file_path))
        elif suffix in ['.txt', '.md']:
            # 纯文本文件使用 LangChain 的 TextLoader
            from langchain_community.document_loaders import TextLoader
            loader = TextLoader(str(file_path), encoding='utf-8')
        else:
            # 其他格式尝试使用 UnstructuredFileLoader
            from langchain_community.document_loaders import UnstructuredFileLoader
            loader = UnstructuredFileLoader(str(file_path))
        
        return loader.load()
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        切分文档
        
        Args:
            documents: 原始文档列表
        
        Returns:
            切分后的文档列表
        """
        return self.splitter.split_documents(documents)
    
    def generate_multi_vectors(self, documents: List[Document]) -> List[Document]:
        """
        生成多向量文档
        
        Args:
            documents: 切分后的文档列表
        
        Returns:
            包含多向量的完整文档列表
        """
        return generate_multi_vectors(
            documents,
            smaller_chunk_size=self.smaller_chunk_size,
            enable_summary=self.enable_summary,
            llm_func=self.llm_func
        )
    
    def process_file(self, file_path: Union[str, Path]) -> List[Document]:
        """
        处理单个文件（完整流程）
        
        Args:
            file_path: 文件路径
        
        Returns:
            处理后的文档列表
        """
        print(f"📄 加载文件: {file_path}")
        docs = self.load_file(file_path)
        print(f"   加载了 {len(docs)} 个原始文档")
        
        print(f"✂️ 切分文档 (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})")
        chunks = self.split_documents(docs)
        print(f"   切分为 {len(chunks)} 个 chunks")
        
        if self.smaller_chunk_size > 0 or self.enable_summary:
            print(f"🔀 生成多向量...")
            final_docs = self.generate_multi_vectors(chunks)
            print(f"   最终文档数: {len(final_docs)}")
            return final_docs
        
        return chunks
    
    def process_directory(
        self,
        dir_path: Union[str, Path],
        recursive: bool = True
    ) -> List[Document]:
        """
        处理整个目录
        
        Args:
            dir_path: 目录路径
            recursive: 是否递归处理子目录
        
        Returns:
            所有处理后的文档列表
        """
        dir_path = Path(dir_path)
        
        if not dir_path.exists():
            raise FileNotFoundError(f"目录不存在: {dir_path}")
        
        # 支持的文件类型
        patterns = ['*.pdf', '*.docx', '*.doc', '*.txt', '*.md']
        
        all_files = []
        for pattern in patterns:
            if recursive:
                all_files.extend(dir_path.rglob(pattern))
            else:
                all_files.extend(dir_path.glob(pattern))
        
        print(f"📁 在 {dir_path} 中找到 {len(all_files)} 个文件")
        
        all_docs = []
        for file_path in all_files:
            try:
                docs = self.process_file(file_path)
                all_docs.extend(docs)
            except Exception as e:
                print(f"❌ 处理 {file_path} 时出错: {e}")
        
        print(f"\n✅ 总共处理了 {len(all_docs)} 个文档片段")
        return all_docs


def quick_process(
    file_path: Union[str, Path],
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> List[Document]:
    """
    快速处理文件的便捷函数
    
    Args:
        file_path: 文件路径
        chunk_size: 块大小
        chunk_overlap: 重叠大小
    
    Returns:
        处理后的文档列表
    """
    processor = DocumentProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return processor.process_file(file_path)


if __name__ == "__main__":
    import sys
    
    # 命令行使用
    if len(sys.argv) < 2:
        print("用法:")
        print("  python document_processor.py <文件路径>")
        print("  python document_processor.py <目录路径>")
        print("\n示例:")
        print("  python document_processor.py document.pdf")
        print("  python document_processor.py ./docs")
        sys.exit(1)
    
    path = sys.argv[1]
    
    # 创建处理器（启用小片段生成）
    processor = DocumentProcessor(
        chunk_size=500,
        chunk_overlap=50,
        smaller_chunk_size=200,  # 生成小片段
        enable_summary=False
    )
    
    if os.path.isfile(path):
        docs = processor.process_file(path)
    else:
        docs = processor.process_directory(path)
    
    # 显示结果
    print(f"\n{'='*60}")
    print("处理结果预览:")
    print(f"{'='*60}")
    
    for i, doc in enumerate(docs[:5]):  # 只显示前5个
        doc_type = doc.metadata.get('multi_vector_type', 'original')
        print(f"\n文档 {i+1} (类型: {doc_type}):")
        print("-" * 40)
        print(doc.page_content[:300])
        if len(doc.page_content) > 300:
            print("...")
    
    if len(docs) > 5:
        print(f"\n... 还有 {len(docs) - 5} 个文档片段")
