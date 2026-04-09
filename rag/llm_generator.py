"""
LLM 生成模块
支持 OpenAI 兼容的 API 接口（Moonshot、OpenAI、硅基流动等）
"""

import os
from typing import List, Tuple, Iterator, Optional, Dict, Any
from abc import ABC, abstractmethod
from openai import OpenAI


class BaseLLM(ABC):
    """
    LLM 基类
    
    定义统一的 LLM 接口，支持不同的 LLM 提供商
    """
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str = "你是一个有帮助的 AI 助手。",
        history: List[Tuple[str, str]] = None
    ) -> str:
        """非流式生成回答"""
        pass
    
    @abstractmethod
    def stream_generate(
        self,
        prompt: str,
        system_prompt: str = "你是一个有帮助的 AI 助手。",
        history: List[Tuple[str, str]] = None
    ) -> Iterator[str]:
        """流式生成回答"""
        pass


class RemoteLLM(BaseLLM):
    """
    远程 LLM 生成器
    
    支持 OpenAI 兼容的 API 接口，包括：
    - Moonshot (Kimi)
    - OpenAI
    - 硅基流动 LLM
    - 其他 OpenAI 兼容接口
    
    使用示例:
        llm = RemoteLLM(
            provider="moonshot",
            api_key="your-api-key",
            model="kimi-k2.5"
        )
        
        # 非流式生成
        response = llm.generate("你好")
        
        # 流式生成
        for chunk in llm.stream_generate("你好"):
            print(chunk, end="")
    """
    
    def __init__(
        self,
        provider: str = "moonshot",
        api_key: str = None,
        model: str = None,
        base_url: str = None,
        temperature: float = 1.0,
        max_tokens: int = 8192,
        **kwargs
    ):
        """
        初始化远程 LLM
        
        Args:
            provider: 供应商 (moonshot, openai, siliconflow)
            api_key: API Key
            model: 模型名称
            base_url: API 基础 URL
            temperature: 采样温度
            max_tokens: 最大生成 Token 数
        """
        self.provider = provider
        self.api_key = api_key
        self.model = model or self._get_default_model(provider)
        self.base_url = base_url or self._get_default_base_url(provider)
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        if not self.api_key:
            raise ValueError(f"请提供 api_key 或设置 {provider.upper()}_API_KEY / LLM_API_KEY 环境变量")
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    def _get_default_model(self, provider: str) -> str:
        """获取默认模型"""
        defaults = {
            "moonshot": "kimi-k2.5",
            "openai": "gpt-4",
            "siliconflow": "Qwen/Qwen2.5-72B-Instruct"
        }
        return defaults.get(provider, "kimi-k2.5")
    
    def _get_default_base_url(self, provider: str) -> str:
        """获取默认 Base URL"""
        defaults = {
            "moonshot": "https://api.moonshot.cn/v1",
            "openai": "https://api.openai.com/v1",
            "siliconflow": "https://api.siliconflow.cn/v1"
        }
        return defaults.get(provider, "https://api.moonshot.cn/v1")
    
    def generate(
        self,
        prompt: str,
        system_prompt: str = "你是一个有帮助的 AI 助手。",
        history: List[Tuple[str, str]] = None
    ) -> str:
        """
        非流式生成回答
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示词
            history: 历史对话 [(role, content), ...]
        
        Returns:
            生成的回答
        """
        messages = [{"role": "system", "content": system_prompt}]
        
        if history:
            for role, content in history:
                messages.append({"role": role, "content": content})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        return response.choices[0].message.content
    
    def stream_generate(
        self,
        prompt: str,
        system_prompt: str = "你是一个有帮助的 AI 助手。",
        history: List[Tuple[str, str]] = None
    ) -> Iterator[str]:
        """
        流式生成回答
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示词
            history: 历史对话 [(role, content), ...]
        
        Yields:
            生成的文本片段
        """
        messages = [{"role": "system", "content": system_prompt}]
        
        if history:
            for role, content in history:
                messages.append({"role": role, "content": content})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True
        )
        
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class RAGPromptTemplate:
    """RAG Prompt 模板管理"""
    
    DEFAULT_RAG_PROMPT = """基于以下检索到的上下文信息，回答用户的问题。如果上下文中没有相关信息，请明确说明你不知道，不要编造答案。

上下文信息：
{context}

用户问题：{query}

请根据上下文信息给出准确、简洁的回答："""

    CHINESE_RAG_PROMPT = """你是一个专业的 AI 助手。请基于以下提供的参考文档，回答用户的问题。

参考文档：
{context}

用户问题：{query}

回答要求：
1. 仅基于提供的参考文档回答问题
2. 如果文档中没有相关信息，请明确说明"根据提供的文档，我无法回答这个问题"
3. 保持回答准确、简洁、有条理
4. 如果可能，请引用文档中的具体信息

请给出你的回答："""

    @classmethod
    def get_prompt(cls, prompt_type: str = "default") -> str:
        """获取指定类型的 Prompt 模板"""
        prompts = {
            "default": cls.DEFAULT_RAG_PROMPT,
            "chinese": cls.CHINESE_RAG_PROMPT
        }
        return prompts.get(prompt_type, cls.DEFAULT_RAG_PROMPT)
    
    @classmethod
    def format_prompt(
        cls,
        query: str,
        context: str,
        prompt_type: str = "default"
    ) -> str:
        """
        格式化 Prompt
        
        Args:
            query: 用户查询
            context: 检索到的上下文
            prompt_type: Prompt 类型
        
        Returns:
            格式化后的 Prompt
        """
        template = cls.get_prompt(prompt_type)
        return template.format(query=query, context=context)


class RAGGenerator:
    """
    RAG 生成器
    整合检索结果和 LLM 生成
    """
    
    def __init__(
        self,
        llm: BaseLLM = None,
        prompt_type: str = "chinese"
    ):
        """
        初始化 RAG 生成器
        
        Args:
            llm: LLM 实例
            prompt_type: Prompt 类型
        """
        self.llm = llm
        self.prompt_type = prompt_type
    
    def generate(
        self,
        query: str,
        documents: List[str],
        history: List[Tuple[str, str]] = None
    ) -> str:
        """
        基于检索文档生成回答
        
        Args:
            query: 用户查询
            documents: 检索到的文档内容列表
            history: 历史对话
        
        Returns:
            生成的回答
        """
        context = "\n\n".join([
            f"[文档 {i+1}]\n{doc}" 
            for i, doc in enumerate(documents)
        ])
        
        prompt = RAGPromptTemplate.format_prompt(
            query=query,
            context=context,
            prompt_type=self.prompt_type
        )
        
        return self.llm.generate(prompt, history=history)
    
    def stream_generate(
        self,
        query: str,
        documents: List[str],
        history: List[Tuple[str, str]] = None
    ) -> Iterator[str]:
        """
        流式生成回答
        
        Args:
            query: 用户查询
            documents: 检索到的文档内容列表
            history: 历史对话
        
        Yields:
            生成的文本片段
        """
        context = "\n\n".join([
            f"[文档 {i+1}]\n{doc}" 
            for i, doc in enumerate(documents)
        ])
        
        prompt = RAGPromptTemplate.format_prompt(
            query=query,
            context=context,
            prompt_type=self.prompt_type
        )
        
        yield from self.llm.stream_generate(prompt, history=history)


def get_llm(config: Dict[str, Any] = None) -> BaseLLM:
    """
    根据配置获取 LLM 实例
    
    Args:
        config: 配置字典，包含 provider, api_key, model 等
    
    Returns:
        BaseLLM 实例
    """
    if config is None:
        from config import get_config
        config = get_config().get_llm_config()
    
    return RemoteLLM(**config)


# 向后兼容别名
MoonshotLLM = RemoteLLM


if __name__ == "__main__":
    # 测试代码
    import sys
    
    api_key = os.getenv("LLM_API_KEY") or os.getenv("MOONSHOT_API_KEY")
    if not api_key:
        print("请设置 LLM_API_KEY 或 MOONSHOT_API_KEY 环境变量")
        sys.exit(1)
    
    llm = RemoteLLM(
        provider="moonshot",
        api_key=api_key,
        model="kimi-k2.5"
    )
    
    print("=" * 60)
    print("测试 Remote LLM")
    print("=" * 60)
    
    # 测试非流式生成
    print("\n1. 非流式生成测试:")
    response = llm.generate("你好，请介绍一下自己")
    print(f"回答: {response}")
    
    # 测试流式生成
    print("\n2. 流式生成测试:")
    print("回答: ", end="", flush=True)
    for chunk in llm.stream_generate("你好"):
        print(chunk, end="", flush=True)
    print()
