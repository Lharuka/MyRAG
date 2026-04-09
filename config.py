"""
配置管理模块
支持从 YAML 文件加载配置，并合并命令行参数

支持的环境变量语法：
- ${ENV_VAR_NAME} 或 $ENV_VAR_NAME：从环境变量读取
- 直接填写：使用填写的值
- 空字符串：尝试从默认环境变量读取
"""

import os
import re
import yaml
from typing import Dict, Any, Optional
from pathlib import Path


class Config:
    """
    配置管理类
    
    加载优先级：
    1. 命令行参数（最高优先级）
    2. 环境变量
    3. YAML 配置文件
    4. 默认值（最低优先级）
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化配置
        
        Args:
            config_path: YAML 配置文件路径
        """
        self.config_path = config_path
        self._config = self._load_default_config()
        
        # 加载 YAML 配置
        if os.path.exists(config_path):
            yaml_config = self._load_yaml_config(config_path)
            # 解析环境变量引用（如 ${ENV_VAR}）
            yaml_config = self._resolve_env_variables(yaml_config)
            self._merge_config(self._config, yaml_config)
        
        # 加载环境变量（覆盖配置文件中的值）
        self._load_env_variables()
    
    def _load_default_config(self) -> Dict[str, Any]:
        """加载默认配置"""
        return {
            "models": {
                "llm": {
                    "provider": "moonshot",
                    "api_key": os.getenv("LLM_API_KEY", ""),
                    "base_url": "https://api.moonshot.cn/v1",
                    "model": "kimi-k2.5",
                    "temperature": 1.0,
                    "max_tokens": 2048
                },
                "embedding": {
                    "provider": "siliconflow",
                    "api_key": os.getenv("EMBEDDING_API_KEY", ""),
                    "base_url": "https://api.siliconflow.cn/v1",
                    "model": "BAAI/bge-m3",
                    "batch_size": 64
                },
                "reranker": {
                    "provider": "siliconflow",
                    "api_key": os.getenv("RERANKER_API_KEY", ""),
                    "base_url": "https://api.siliconflow.cn/v1",
                    "model": "BAAI/bge-reranker-v2-m3",
                    "enabled": True
                }
            },
            "vectorstore": {
                "persist_directory": "./chroma_db",
                "collection_name": "default",
                "similarity_threshold": 0.5
            },
            "document": {
                "chunk_size": 500,
                "chunk_overlap": 50,
                "enable_multi_vector": True,
                "smaller_chunk_size": 200
            },
            "retrieval": {
                "top_k": 10,
                "enable_multi_query": True,
                "num_multi_queries": 3,
                "enable_reranker": True,
                "rerank_k": 5
            },
            "advanced_rag": {
                "enable_hyde": False,
                "enable_query_decomposition": False
            },
            "chat": {
                "stream": True,
                "use_history": False,
                "max_history": 10,
                "show_sources": False
            },
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            }
        }
    
    def _load_yaml_config(self, path: str) -> Dict[str, Any]:
        """加载 YAML 配置文件"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                return config if config else {}
        except Exception as e:
            print(f"⚠️  加载配置文件失败: {e}")
            return {}
    
    def _resolve_env_variables(self, config: Any) -> Any:
        """
        递归解析配置中的环境变量引用
        
        支持语法：
        - ${ENV_VAR_NAME} 或 $ENV_VAR_NAME
        
        Args:
            config: 配置值（可以是 dict, list, str 或其他类型）
        
        Returns:
            解析后的配置值
        """
        if isinstance(config, dict):
            return {key: self._resolve_env_variables(value) for key, value in config.items()}
        elif isinstance(config, list):
            return [self._resolve_env_variables(item) for item in config]
        elif isinstance(config, str):
            return self._resolve_env_string(config)
        else:
            return config
    
    def _resolve_env_string(self, value: str) -> str:
        """
        解析字符串中的环境变量引用
        
        Args:
            value: 配置字符串值
        
        Returns:
            解析后的字符串值
        """
        # 匹配 ${ENV_VAR} 或 $ENV_VAR
        pattern = r'\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)'
        
        def replace_env_var(match):
            # 获取环境变量名（从第一个或第二个捕获组）
            env_var = match.group(1) or match.group(2)
            env_value = os.getenv(env_var)
            if env_value is None:
                print(f"⚠️  警告: 环境变量 {env_var} 未设置")
                return match.group(0)  # 返回原始值
            return env_value
        
        return re.sub(pattern, replace_env_var, value)
    
    def _merge_config(self, base: Dict[str, Any], update: Dict[str, Any]):
        """
        递归合并配置字典
        
        Args:
            base: 基础配置
            update: 更新的配置
        """
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(base[key], value)
            else:
                base[key] = value
    
    def _load_env_variables(self):
        """从环境变量加载 API Key"""
        # 向后兼容旧的环境变量名称
        if "LLM_API_KEY" in os.environ:
            self._config["models"]["llm"]["api_key"] = os.environ["LLM_API_KEY"]
        elif "MOONSHOT_API_KEY" in os.environ:
            self._config["models"]["llm"]["api_key"] = os.environ["MOONSHOT_API_KEY"]
        
        if "EMBEDDING_API_KEY" in os.environ:
            self._config["models"]["embedding"]["api_key"] = os.environ["EMBEDDING_API_KEY"]
        elif "SILICONFLOW_API_KEY" in os.environ:
            self._config["models"]["embedding"]["api_key"] = os.environ["SILICONFLOW_API_KEY"]
        
        if "RERANKER_API_KEY" in os.environ:
            self._config["models"]["reranker"]["api_key"] = os.environ["RERANKER_API_KEY"]
        elif "SILICONFLOW_API_KEY" in os.environ:
            self._config["models"]["reranker"]["api_key"] = os.environ["SILICONFLOW_API_KEY"]
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            key_path: 配置路径，如 "models.llm.api_key"
            default: 默认值
        
        Returns:
            配置值
        """
        keys = key_path.split('.')
        value = self._config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def set(self, key_path: str, value: Any):
        """
        设置配置值
        
        Args:
            key_path: 配置路径
            value: 值
        """
        keys = key_path.split('.')
        config = self._config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value
    
    def update_from_args(self, args):
        """
        从命令行参数更新配置
        
        Args:
            args: argparse.Namespace 对象
        """
        # 模型相关
        if hasattr(args, 'embedding_model') and args.embedding_model:
            self.set("models.embedding.model", args.embedding_model)
        
        if hasattr(args, 'llm_model') and args.llm_model:
            self.set("models.llm.model", args.llm_model)
        
        # 向量库相关
        if hasattr(args, 'db') and args.db:
            self.set("vectorstore.persist_directory", args.db)
        
        if hasattr(args, 'collection') and args.collection:
            self.set("vectorstore.collection_name", args.collection)
        
        # 检索相关
        if hasattr(args, 'top_k') and args.top_k is not None:
            self.set("retrieval.top_k", args.top_k)
        
        if hasattr(args, 'rerank_k') and args.rerank_k is not None:
            self.set("retrieval.rerank_k", args.rerank_k)
        
        if hasattr(args, 'enable_multi_query') and args.enable_multi_query is not None:
            self.set("retrieval.enable_multi_query", args.enable_multi_query)
        
        if hasattr(args, 'enable_reranker') and args.enable_reranker is not None:
            self.set("retrieval.enable_reranker", args.enable_reranker)
        
        # 文档处理相关
        if hasattr(args, 'chunk_size') and args.chunk_size is not None:
            self.set("document.chunk_size", args.chunk_size)
        
        if hasattr(args, 'chunk_overlap') and args.chunk_overlap is not None:
            self.set("document.chunk_overlap", args.chunk_overlap)
        
        # 高级 RAG
        if hasattr(args, 'hyde') and args.hyde:
            self.set("advanced_rag.enable_hyde", True)
        
        if hasattr(args, 'enable_decomposition') and args.enable_decomposition:
            self.set("advanced_rag.enable_query_decomposition", True)
        
        # 对话相关
        if hasattr(args, 'stream') and args.stream is not None:
            self.set("chat.stream", args.stream)
        
        if hasattr(args, 'use_history') and args.use_history:
            self.set("chat.use_history", True)
        
        if hasattr(args, 'show_sources') and args.show_sources:
            self.set("chat.show_sources", True)
    
    def get_llm_config(self) -> Dict[str, Any]:
        """获取 LLM 模型配置"""
        return self._config["models"]["llm"]
    
    def get_embedding_config(self) -> Dict[str, Any]:
        """获取 Embedding 模型配置"""
        return self._config["models"]["embedding"]
    
    def get_reranker_config(self) -> Dict[str, Any]:
        """获取 Reranker 模型配置"""
        return self._config["models"]["reranker"]
    
    def get_vectorstore_config(self) -> Dict[str, Any]:
        """获取向量库配置"""
        return self._config["vectorstore"]
    
    def get_document_config(self) -> Dict[str, Any]:
        """获取文档处理配置"""
        return self._config["document"]
    
    def get_retrieval_config(self) -> Dict[str, Any]:
        """获取检索配置"""
        return self._config["retrieval"]
    
    def get_advanced_rag_config(self) -> Dict[str, Any]:
        """获取高级 RAG 配置"""
        return self._config["advanced_rag"]
    
    def get_chat_config(self) -> Dict[str, Any]:
        """获取对话配置"""
        return self._config["chat"]
    
    def is_reranker_enabled(self) -> bool:
        """检查是否启用重排序"""
        # 优先使用 retrieval.enable_reranker，如果不存在则使用 models.reranker.enabled
        return self.get("retrieval.enable_reranker", self.get("models.reranker.enabled", True))
    
    def validate_api_keys(self) -> bool:
        """
        验证 API Key 是否已配置
        
        Returns:
            是否有效
        """
        llm_key = self.get("models.llm.api_key")
        embedding_key = self.get("models.embedding.api_key")
        reranker_key = self.get("models.reranker.api_key")
        
        missing = []
        if not llm_key:
            missing.append("LLM_API_KEY (或 MOONSHOT_API_KEY)")
        if not embedding_key:
            missing.append("EMBEDDING_API_KEY (或 SILICONFLOW_API_KEY)")
        if not reranker_key and self.is_reranker_enabled():
            missing.append("RERANKER_API_KEY (或 SILICONFLOW_API_KEY)")
        
        if missing:
            print("❌ 错误: 缺少以下 API Key:")
            for key in missing:
                print(f"   - {key}")
            print("\n请设置环境变量或在 config.yaml 中配置")
            return False
        
        return True
    
    def print_config(self):
        """打印当前配置（隐藏 API Key）"""
        import json
        
        # 创建副本，隐藏敏感信息
        config_copy = json.loads(json.dumps(self._config))
        
        # 隐藏 API Key
        if "models" in config_copy:
            for model_type in config_copy["models"]:
                if "api_key" in config_copy["models"][model_type]:
                    key = config_copy["models"][model_type]["api_key"]
                    if key:
                        config_copy["models"][model_type]["api_key"] = "***" + key[-4:] if len(key) > 4 else "***"
        
        print("=" * 60)
        print("当前配置:")
        print("=" * 60)
        print(yaml.dump(config_copy, allow_unicode=True, sort_keys=False))


# 全局配置实例
_config_instance: Optional[Config] = None


def get_config(config_path: str = "config.yaml") -> Config:
    """
    获取全局配置实例
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        Config 实例
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_path)
    return _config_instance


def reload_config(config_path: str = "config.yaml") -> Config:
    """
    重新加载配置
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        Config 实例
    """
    global _config_instance
    _config_instance = Config(config_path)
    return _config_instance


if __name__ == "__main__":
    # 测试配置加载
    config = get_config()
    
    # 验证 API Key
    if config.validate_api_keys():
        print("✅ API Key 验证通过")
    
    # 打印配置
    config.print_config()
    
    # 测试获取配置
    print("\n测试获取配置:")
    print(f"  LLM Provider: {config.get('models.llm.provider')}")
    print(f"  LLM Model: {config.get('models.llm.model')}")
    print(f"  Embedding Provider: {config.get('models.embedding.provider')}")
    print(f"  Embedding Model: {config.get('models.embedding.model')}")
    print(f"  Reranker Provider: {config.get('models.reranker.provider')}")
    print(f"  Reranker Model: {config.get('models.reranker.model')}")
