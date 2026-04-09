"""
中文文本切分器
支持递归切分和基于标点的切分
"""

import re
from typing import List, Optional, Any, Iterable
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class ChineseRecursiveTextSplitter(RecursiveCharacterTextSplitter):
    """
    中文递归文本切分器
    
    特点：
    1. 优先在语义边界切分（段落 -> 句子 -> 短语）
    2. 支持中英文标点
    3. 保留分隔符，确保语义连贯
    4. 智能合并小片段
    
    使用示例：
        splitter = ChineseRecursiveTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(documents)
    """
    
    def __init__(
        self,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True,
        is_separator_regex: bool = True,
        **kwargs: Any
    ) -> None:
        """
        初始化切分器
        
        Args:
            separators: 分隔符列表，按优先级排序
            keep_separator: 是否保留分隔符
            is_separator_regex: 分隔符是否为正则表达式
            chunk_size: 每个块的最大字符数
            chunk_overlap: 相邻块之间的重叠字符数
            length_function: 计算长度的函数，默认 len
        """
        super().__init__(keep_separator=keep_separator, **kwargs)
        
        # 默认分隔符优先级：段落 > 换行 > 中文句末 > 英文句末 > 分号 > 逗号
        self._separators = separators or [
            "\n\n",                    # 段落
            "\n",                      # 换行
            "。|！|？",               # 中文句末标点
            r"\.\s|\!\s|\?\s",     # 英文句末标点
            r"；|;\s",               # 分号
            r"，|,\s"                # 逗号
        ]
        self._is_separator_regex = is_separator_regex

    def _split_text_with_regex(self, text: str, separator: str, keep_sep: bool) -> List[str]:
        """使用正则表达式切分文本"""
        if not separator:
            return list(text)
        
        if keep_sep:
            splits = re.split(f"({separator})", text)
            # 合并分隔符和前一个片段
            result = []
            for i in range(0, len(splits) - 1, 2):
                if i + 1 < len(splits):
                    result.append(splits[i] + splits[i + 1])
                else:
                    result.append(splits[i])
            if len(splits) % 2 == 1:
                result.append(splits[-1])
            return [s for s in result if s]
        else:
            splits = re.split(separator, text)
            return [s for s in splits if s]

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """
        递归切分文本
        
        策略：
        1. 尝试使用当前分隔符切分
        2. 如果 chunk 太大，使用下一个分隔符递归切分
        3. 合并小片段到接近 chunk_size
        """
        final_chunks = []
        
        # 选择最合适的分隔符
        separator = separators[-1]  # 默认使用最后一个（最细粒度）
        new_separators = []
        
        for i, sep in enumerate(separators):
            _sep = sep if self._is_separator_regex else re.escape(sep)
            if re.search(_sep, text):
                separator = sep
                new_separators = separators[i + 1:]
                break
        
        # 切分文本
        _sep = separator if self._is_separator_regex else re.escape(separator)
        splits = self._split_text_with_regex(text, _sep, self._keep_separator)
        
        # 处理切分结果
        good_splits = []
        separator_to_use = "" if self._keep_separator else separator
        
        for s in splits:
            if self._length_function(s) < self._chunk_size:
                good_splits.append(s)
            else:
                # 当前片段太大，先合并已收集的好片段
                if good_splits:
                    merged = self._merge_splits(good_splits, separator_to_use)
                    final_chunks.extend(merged)
                    good_splits = []
                
                # 递归切分大片段
                if not new_separators:
                    final_chunks.append(s)
                else:
                    other_chunks = self._split_text(s, new_separators)
                    final_chunks.extend(other_chunks)
        
        # 合并最后的好片段
        if good_splits:
            merged = self._merge_splits(good_splits, separator_to_use)
            final_chunks.extend(merged)
        
        # 清理多余换行符
        return [
            re.sub(r"\n{2,}", "\n", chunk.strip())
            for chunk in final_chunks
            if chunk.strip()
        ]

    def split_text(self, text: str) -> List[str]:
        """切分文本"""
        return self._split_text(text, self._separators)


class ChineseTextSplitter:
    """
    简单中文文本切分器
    基于中文标点符号进行切分
    """
    
    def __init__(self, sentence_size: int = 250, **kwargs):
        self.sentence_size = sentence_size
    
    def split_text(self, text: str) -> List[str]:
        """
        根据中文标点切分文本
        
        支持的标点：。！？；，
        """
        # 标准化空白字符
        text = re.sub(r"\s+", " ", text)
        
        # 使用正则表达式切分句子
        # 匹配句末标点和可能的引号
        pattern = re.compile(
            r'([﹒﹔﹖﹗．。！？]["\'""」』]{0,2}|(?=["\'"「『]{1,2}|$))'
        )
        
        sentences = []
        parts = pattern.split(text)
        
        current = ""
        for part in parts:
            if pattern.match(part):
                current += part
                if len(current) > 10:  # 过滤太短的片段
                    sentences.append(current.strip())
                current = ""
            else:
                current += part
        
        if current.strip():
            sentences.append(current.strip())
        
        return sentences


def split_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    splitter_type: str = "recursive"
) -> List[Document]:
    """
    切分文档的便捷函数
    
    Args:
        documents: 文档列表
        chunk_size: 块大小
        chunk_overlap: 重叠大小
        splitter_type: 切分器类型 ("recursive" 或 "simple")
    
    Returns:
        切分后的文档列表
    """
    if splitter_type == "recursive":
        splitter = ChineseRecursiveTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    else:
        splitter = ChineseTextSplitter(sentence_size=chunk_size)
    
    return splitter.split_documents(documents)


if __name__ == "__main__":
    # 测试代码
    test_text = """
    自然语言处理（NLP）是人工智能领域的重要分支。
    它研究如何实现人与计算机之间用自然语言进行有效通信。
    
    NLP 的应用非常广泛，包括：
    1. 机器翻译：将一种语言自动翻译成另一种语言。
    2. 情感分析：识别文本中的情感倾向。
    3. 问答系统：自动回答用户的问题。
    
    随着深度学习的发展，NLP 技术取得了巨大进步。
    大型语言模型如 GPT、BERT 等在多个任务上取得了突破性成果。
    """
    
    print("=" * 60)
    print("测试 ChineseRecursiveTextSplitter")
    print("=" * 60)
    
    splitter = ChineseRecursiveTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )
    
    chunks = splitter.split_text(test_text)
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i+1} (长度: {len(chunk)}):")
        print("-" * 40)
        print(chunk)
    
    print(f"\n共生成 {len(chunks)} 个 chunks")
