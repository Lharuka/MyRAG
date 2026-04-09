"""
查询扩展模块
支持多查询生成和查询改写
"""

import os
from typing import List
from langchain_core.prompts import PromptTemplate


class QueryExpansion:
    """
    查询扩展器
    
    使用 LLM 将一个查询扩展为多个语义相关的查询变体，
    以提高检索的召回率。
    
    使用示例:
        expansion = QueryExpansion(llm_client)
        queries = expansion.generate_multi_queries("什么是RAG？", num_queries=3)
    """
    
    DEFAULT_MULTI_QUERY_PROMPT = """你是一个专业的搜索助手。请根据用户的原始问题，生成 {num_queries} 个不同表述但语义相同的查询变体。
这些查询变体应该：
1. 保持与原问题相同的核心语义
2. 使用不同的关键词和表达方式
3. 覆盖原问题可能的不同理解角度
4. 每个查询变体单独一行

原始问题: {question}

请生成 {num_queries} 个查询变体（只输出生成的查询，每行一个，不要编号）："""

    DEFAULT_HYDE_PROMPT = """基于以下问题，生成一个假设性的答案文档。
这个文档应该包含回答问题所需的关键信息。

问题: {question}

假设性文档:"""

    def __init__(
        self,
        llm_client=None,
        api_key: str = None,
        base_url: str = "https://api.moonshot.cn/v1",
        model: str = "kimi-k2.5"
    ):
        """
        初始化查询扩展器
        
        Args:
            llm_client: LLM 客户端实例（可选）
            api_key: API Key（如果未提供 llm_client）
            base_url: API 基础 URL
            model: 模型名称
        """
        if llm_client:
            self.llm = llm_client
        else:
            # 尝试使用默认 LLM
            from rag.llm_generator import RemoteLLM
            self.llm = RemoteLLM(
                provider="moonshot",
                api_key=api_key or os.getenv("LLM_API_KEY") or os.getenv("MOONSHOT_API_KEY"),
                model=model,
                base_url=base_url
            )
    
    def generate_multi_queries(
        self,
        query: str,
        num_queries: int = 3,
        prompt_template: str = None
    ) -> List[str]:
        """
        生成多个查询变体（Multi-Query）
        
        Args:
            query: 原始查询
            num_queries: 生成的查询数量
            prompt_template: 自定义 Prompt 模板
        
        Returns:
            查询列表（包含原始查询）
        """
        if prompt_template is None:
            prompt_template = self.DEFAULT_MULTI_QUERY_PROMPT
        
        prompt = prompt_template.format(
            question=query,
            num_queries=num_queries
        )
        
        try:
            response = self.llm.generate(prompt)
            
            # 解析生成的查询
            generated_queries = [
                q.strip() 
                for q in response.strip().split('\n') 
                if q.strip() and not q.strip().startswith(('1.', '2.', '3.', '-', '*'))
            ]
            
            # 清理编号前缀
            cleaned_queries = []
            for q in generated_queries:
                # 移除常见的编号格式
                import re
                q = re.sub(r'^\d+[\.、)\]\s]+', '', q)
                q = re.sub(r'^[-*•]\s*', '', q)
                if q.strip():
                    cleaned_queries.append(q.strip())
            
            # 确保包含原始查询，并去重
            all_queries = [query] + cleaned_queries
            
            # 去重同时保持顺序
            seen = set()
            unique_queries = []
            for q in all_queries:
                if q.lower() not in seen:
                    seen.add(q.lower())
                    unique_queries.append(q)
            
            return unique_queries[:num_queries + 1]
            
        except Exception as e:
            print(f"生成多查询时出错: {e}")
            # 出错时返回原始查询
            return [query]
    
    def generate_hyde_document(
        self,
        query: str,
        prompt_template: str = None
    ) -> str:
        """
        生成 HyDE (Hypothetical Document Embeddings) 假设文档
        
        生成一个假设性的答案文档，用于与真实文档进行相似度比较。
        这种方法在某些场景下可以提高检索效果。
        
        Args:
            query: 用户查询
            prompt_template: 自定义 Prompt 模板
        
        Returns:
            假设性文档内容
        """
        if prompt_template is None:
            prompt_template = self.DEFAULT_HYDE_PROMPT
        
        prompt = prompt_template.format(question=query)
        
        try:
            response = self.llm.generate(prompt)
            return response.strip()
        except Exception as e:
            print(f"生成 HyDE 文档时出错: {e}")
            return query  # 出错时返回原始查询
    
    def rewrite_query(
        self,
        query: str,
        rewrite_type: str = "concise"
    ) -> str:
        """
        改写查询
        
        Args:
            query: 原始查询
            rewrite_type: 改写类型 (concise/verbose/keywords)
        
        Returns:
            改写后的查询
        """
        prompts = {
            "concise": "请将以下查询改写得更加简洁明确：\n\n{query}\n\n简洁版本:",
            "verbose": "请将以下查询扩展得更详细，添加更多相关细节：\n\n{query}\n\n详细版本:",
            "keywords": "请从以下查询中提取关键概念，并重组成适合检索的形式：\n\n{query}\n\n关键词版本:"
        }
        
        prompt = prompts.get(rewrite_type, prompts["concise"]).format(query=query)
        
        try:
            response = self.llm.generate(prompt)
            return response.strip()
        except Exception as e:
            print(f"改写查询时出错: {e}")
            return query
    
    def decompose_query(
        self,
        query: str
    ) -> List[str]:
        """
        分解复杂查询为多个子查询
        
        适用于复杂的多步骤问题
        
        Args:
            query: 复杂查询
        
        Returns:
            子查询列表
        """
        prompt = """请将以下复杂问题分解为多个简单的子问题。
每个子问题应该可以独立回答，并且所有子问题的答案组合起来可以回答原始问题。

原始问题: {query}

请列出 2-4 个子问题（每行一个，不要编号）：""".format(query=query)
        
        try:
            response = self.llm.generate(prompt)
            
            sub_queries = [
                q.strip() 
                for q in response.strip().split('\n') 
                if q.strip() and not q.strip().startswith(('1.', '2.', '3.', '4.', '-', '*'))
            ]
            
            # 清理编号前缀
            import re
            cleaned_queries = []
            for q in sub_queries:
                q = re.sub(r'^\d+[\.、)\]\s]+', '', q)
                q = re.sub(r'^[-*•]\s*', '', q)
                if q.strip():
                    cleaned_queries.append(q.strip())
            
            return cleaned_queries if cleaned_queries else [query]
            
        except Exception as e:
            print(f"分解查询时出错: {e}")
            return [query]


class QueryRouter:
    """
    查询路由器
    
    根据查询内容决定路由到不同的数据源或处理方式
    """
    
    def __init__(self, llm_client=None):
        self.llm = llm_client
    
    def route_to_knowledge_base(
        self,
        query: str,
        available_kbs: List[str]
    ) -> List[str]:
        """
        将查询路由到相关的知识库
        
        Args:
            query: 用户查询
            available_kbs: 可用的知识库列表
        
        Returns:
            相关的知识库名称列表
        """
        if not available_kbs or len(available_kbs) <= 1:
            return available_kbs
        
        kb_list = "\n".join([f"- {kb}" for kb in available_kbs])
        
        prompt = f"""根据用户的查询，判断应该从哪些知识库中检索信息。

可用知识库:
{kb_list}

用户查询: {query}

请列出所有相关的知识库名称（每行一个）:"""
        
        try:
            response = self.llm.generate(prompt)
            
            relevant_kbs = []
            for line in response.strip().split('\n'):
                line = line.strip()
                for kb in available_kbs:
                    if kb in line:
                        relevant_kbs.append(kb)
                        break
            
            return relevant_kbs if relevant_kbs else available_kbs[:1]
            
        except Exception as e:
            print(f"路由查询时出错: {e}")
            return available_kbs[:1]


if __name__ == "__main__":
    # 测试代码
    import sys
    
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key:
        print("请设置 MOONSHOT_API_KEY 环境变量")
        sys.exit(1)
    
    print("=" * 60)
    print("测试查询扩展")
    print("=" * 60)
    
    expansion = QueryExpansion(api_key=api_key)
    
    # 测试多查询生成
    query = "什么是RAG技术？"
    print(f"\n原始查询: {query}")
    
    print("\n多查询扩展结果:")
    multi_queries = expansion.generate_multi_queries(query, num_queries=3)
    for i, q in enumerate(multi_queries, 1):
        print(f"  {i}. {q}")
    
    # 测试 HyDE
    print("\nHyDE 假设文档:")
    hyde_doc = expansion.generate_hyde_document(query)
    print(f"  {hyde_doc[:150]}...")
    
    # 测试查询改写
    print("\n查询改写（简洁版）:")
    rewritten = expansion.rewrite_query(query, "concise")
    print(f"  {rewritten}")
