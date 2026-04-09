"""
RRF (Reciprocal Rank Fusion) 融合模块
支持多路召回结果融合
"""

from typing import List, Tuple, Dict, Any, Hashable, Iterator, Iterable, Callable, TypeVar
from collections import defaultdict
from langchain_core.documents import Document

T = TypeVar("T")
H = TypeVar("H", bound=Hashable)


class RRFFusion:
    """
    Reciprocal Rank Fusion 实现
    
    RRF 是一种将多个排序列表融合成单个排序列表的方法，
    通过对每个列表中的文档的倒数排名进行加权求和来计算最终分数。
    
    公式: score(d) = Σ(1 / (k + rank_d))
    其中 k 是常数（通常取 60），rank_d 是文档在当前列表中的排名
    
    参考论文: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
    
    使用示例:
        # 融合多个检索器的结果
        results1 = retriever1.search(query)  # [(doc, score), ...]
        results2 = retriever2.search(query)
        results3 = retriever3.search(query)
        
        fused_results = RRFFusion.fuse([
            results1, results2, results3
        ], top_k=10)
    """
    
    def __init__(self, k: int = 60):
        """
        初始化 RRF 融合器
        
        Args:
            k: RRF 常数，控制低排名文档的分数衰减速度
               较小的 k 值会让排名靠前的文档权重更高
        """
        self.k = k
    
    @staticmethod
    def _unique_by_key(iterable: Iterable[T], key: Callable[[T], H]) -> Iterator[T]:
        """根据 key 函数去重，保持顺序"""
        seen = set()
        for item in iterable:
            k = key(item)
            if k not in seen:
                seen.add(k)
                yield item
    
    @staticmethod
    def _get_doc_id(doc: Document) -> str:
        """获取文档唯一标识"""
        # 优先使用 metadata 中的 id
        if hasattr(doc, 'metadata') and doc.metadata:
            doc_id = doc.metadata.get('id')
            if doc_id:
                return str(doc_id)
        # 否则使用 page_content 的 hash
        return str(hash(doc.page_content))
    
    @classmethod
    def fuse_rankings(
        cls,
        rankings: List[List[Tuple[Document, float]]],
        top_k: int = 10,
        k: int = 60,
        weights: List[float] = None
    ) -> List[Tuple[Document, float]]:
        """
        融合多个排序列表
        
        Args:
            rankings: 多个排序列表，每个列表是 [(Document, score), ...]
            top_k: 返回前 K 个结果
            k: RRF 常数
            weights: 每个列表的权重（可选）
        
        Returns:
            [(Document, rrf_score), ...] 按 RRF 分数排序
        """
        if not rankings:
            return []
        
        # 如果没有提供权重，使用等权重
        if weights is None:
            weights = [1.0] * len(rankings)
        
        assert len(weights) == len(rankings), "权重数量必须等于排序列表数量"
        
        # 存储每个文档的 RRF 分数
        rrf_scores: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"doc": None, "score": 0.0})
        
        # 遍历每个排序列表
        for list_idx, (ranking, weight) in enumerate(zip(rankings, weights)):
            # 遍历列表中的每个文档
            for rank, (doc, _) in enumerate(ranking, start=1):
                doc_id = cls._get_doc_id(doc)
                
                # RRF 公式: score = weight * (1 / (k + rank))
                rrf_score = weight * (1 / (k + rank))
                
                rrf_scores[doc_id]["doc"] = doc
                rrf_scores[doc_id]["score"] += rrf_score
        
        # 转换为列表并排序
        results = [
            (info["doc"], info["score"])
            for doc_id, info in rrf_scores.items()
        ]
        
        # 按 RRF 分数降序排序
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_k]
    
    @classmethod
    def fuse_with_deduplication(
        cls,
        rankings: List[List[Tuple[Document, float]]],
        top_k: int = 10,
        k: int = 60,
        similarity_threshold: float = 0.9
    ) -> List[Tuple[Document, float]]:
        """
        融合多个排序列表，并进行内容去重
        
        Args:
            rankings: 多个排序列表
            top_k: 返回前 K 个结果
            k: RRF 常数
            similarity_threshold: 内容相似度阈值（未实现精确比较，使用简单包含关系）
        
        Returns:
            [(Document, rrf_score), ...]
        """
        # 先进行 RRF 融合
        fused = cls.fuse_rankings(rankings, top_k=top_k * 2, k=k)
        
        # 去重：移除内容高度相似的文档
        unique_results = []
        seen_content_hashes = set()
        
        for doc, score in fused:
            content_hash = hash(doc.page_content[:100])  # 使用前100字符的hash
            
            if content_hash not in seen_content_hashes:
                seen_content_hashes.add(content_hash)
                unique_results.append((doc, score))
                
                if len(unique_results) >= top_k:
                    break
        
        return unique_results
    
    @classmethod
    def fuse_vector_and_keyword(
        cls,
        vector_results: List[Tuple[Document, float]],
        keyword_results: List[Tuple[Document, float]],
        vector_weight: float = 1.0,
        keyword_weight: float = 1.0,
        top_k: int = 10,
        k: int = 60
    ) -> List[Tuple[Document, float]]:
        """
        融合向量检索和关键词检索结果（最常见的双路召回场景）
        
        Args:
            vector_results: 向量检索结果 [(doc, similarity_score), ...]
            keyword_results: 关键词检索结果 [(doc, bm25_score), ...]
            vector_weight: 向量检索权重
            keyword_weight: 关键词检索权重
            top_k: 返回前 K 个结果
            k: RRF 常数
        
        Returns:
            [(Document, rrf_score), ...]
        """
        return cls.fuse_rankings(
            [vector_results, keyword_results],
            top_k=top_k,
            k=k,
            weights=[vector_weight, keyword_weight]
        )
    
    @classmethod
    def weighted_fuse(
        cls,
        rankings: List[List[Tuple[Document, float]]],
        top_k: int = 10,
        k: int = 60,
        weights: List[float] = None
    ) -> List[Tuple[Document, float]]:
        """
        带权重的 RRF 融合
        
        可以为不同的召回源设置不同的权重，
        例如：向量检索权重 1.5，关键词检索权重 1.0
        
        Args:
            rankings: 多个排序列表
            top_k: 返回前 K 个结果
            k: RRF 常数
            weights: 权重列表
        
        Returns:
            [(Document, rrf_score), ...]
        """
        return cls.fuse_rankings(rankings, top_k=top_k, k=k, weights=weights)


class SimpleFusion:
    """
    简单的融合策略（非 RRF）
    
    用于对比测试或特定场景
    """
    
    @staticmethod
    def linear_combination(
        rankings: List[List[Tuple[Document, float]]],
        top_k: int = 10,
        weights: List[float] = None
    ) -> List[Tuple[Document, float]]:
        """
        线性加权融合
        
        直接使用原始分数进行加权求和
        注意：不同检索方法的分数可能不在同一量级
        
        Args:
            rankings: 多个排序列表
            top_k: 返回前 K 个结果
            weights: 权重列表
        
        Returns:
            [(Document, combined_score), ...]
        """
        if not rankings:
            return []
        
        if weights is None:
            weights = [1.0] * len(rankings)
        
        # 归一化分数并加权求和
        doc_scores: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"doc": None, "score": 0.0})
        
        for ranking, weight in zip(rankings, weights):
            if not ranking:
                continue
            
            # 获取当前列表的最大分数用于归一化
            max_score = max(score for _, score in ranking) if ranking else 1.0
            
            for doc, score in ranking:
                doc_id = RRFFusion._get_doc_id(doc)
                normalized_score = (score / max_score) * weight if max_score > 0 else 0
                
                doc_scores[doc_id]["doc"] = doc
                doc_scores[doc_id]["score"] += normalized_score
        
        results = [(info["doc"], info["score"]) for info in doc_scores.values()]
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_k]
    
    @staticmethod
    def interleave(
        rankings: List[List[Tuple[Document, float]]],
        top_k: int = 10
    ) -> List[Tuple[Document, float]]:
        """
        交错融合
        
        轮流从每个列表中取一个文档
        
        Args:
            rankings: 多个排序列表
            top_k: 返回前 K 个结果
        
        Returns:
            [(Document, rank), ...]
        """
        seen_ids = set()
        results = []
        
        max_len = max(len(r) for r in rankings) if rankings else 0
        
        for i in range(max_len):
            for ranking in rankings:
                if i < len(ranking):
                    doc, score = ranking[i]
                    doc_id = RRFFusion._get_doc_id(doc)
                    
                    if doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        results.append((doc, len(results) + 1))
                        
                        if len(results) >= top_k:
                            return results
        
        return results


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("测试 RRF 融合")
    print("=" * 60)
    
    # 创建测试文档
    docs = [
        Document(page_content="机器学习是人工智能的重要分支", metadata={"id": "doc1"}),
        Document(page_content="深度学习使用神经网络", metadata={"id": "doc2"}),
        Document(page_content="自然语言处理让计算机理解语言", metadata={"id": "doc3"}),
        Document(page_content="计算机视觉识别图像内容", metadata={"id": "doc4"}),
        Document(page_content="强化学习通过试错学习", metadata={"id": "doc5"}),
    ]
    
    # 模拟两个检索器的结果（不同排序）
    retriever1_results = [
        (docs[0], 0.9),  # 机器学习
        (docs[1], 0.8),  # 深度学习
        (docs[2], 0.7),  # NLP
        (docs[4], 0.6),  # 强化学习
    ]
    
    retriever2_results = [
        (docs[1], 0.95), # 深度学习
        (docs[0], 0.85), # 机器学习
        (docs[3], 0.75), # 计算机视觉
        (docs[2], 0.65), # NLP
    ]
    
    print("\n检索器 1 结果:")
    for i, (doc, score) in enumerate(retriever1_results, 1):
        print(f"  {i}. [{score:.2f}] {doc.page_content}")
    
    print("\n检索器 2 结果:")
    for i, (doc, score) in enumerate(retriever2_results, 1):
        print(f"  {i}. [{score:.2f}] {doc.page_content}")
    
    # RRF 融合
    print("\nRRF 融合结果 (k=60):")
    fused = RRFFusion.fuse_rankings(
        [retriever1_results, retriever2_results],
        top_k=5,
        k=60
    )
    for i, (doc, score) in enumerate(fused, 1):
        print(f"  {i}. [RRF: {score:.4f}] {doc.page_content}")
    
    # 带权重的 RRF 融合
    print("\n加权 RRF 融合结果 (检索器1权重 2.0, 检索器2权重 1.0):")
    weighted_fused = RRFFusion.weighted_fuse(
        [retriever1_results, retriever2_results],
        top_k=5,
        weights=[2.0, 1.0]
    )
    for i, (doc, score) in enumerate(weighted_fused, 1):
        print(f"  {i}. [RRF: {score:.4f}] {doc.page_content}")
