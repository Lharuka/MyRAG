# MyRAG - 模块化 RAG 系统

一个基于 Python 的模块化检索增强生成（RAG）系统，支持多种文档格式、多路召回策略和灵活的模型配置。

## 📢 声明
**几乎纯 Vibe Coding 生成，使用 `kimi-code/kimi-for-coding`。**

## ✨ 项目特色

### 🏗️ 模块化架构
- **核心层（core）**：文档处理、Embedding、向量存储等基础功能
- **RAG层（rag）**：LLM生成、重排序、查询扩展、多路召回融合
- **配置驱动**：通过 YAML 配置文件管理所有参数，无需修改代码

### 📄 文档处理
- 支持 PDF、Word、TXT、Markdown 等多种格式
- OCR 识别扫描版文档中的文字和图片
- 表格提取（转换为 Markdown 格式）
- 中文智能切分（保留语义边界）

### 🔍 多路召回策略
- **多查询扩展（Multi-Query）**：生成多个查询变体，提高召回率
- **HyDE**：基于假设文档的检索
- **查询分解（Decomposition）**：处理复杂多步骤问题
- **RRF 融合**：Reciprocal Rank Fusion 多路结果融合

### 🎯 检索优化
- 向量检索（支持多种 Embedding 模型）
- 重排序（Reranker）精排 Top-K 结果
- 相似度阈值过滤
- 元数据过滤

### 🤖 模型支持
| 类型 | 支持方式 | 默认模型 |
|------|---------|---------|
| LLM | 远程 API | Moonshot (kimi-k2.5) |
| Embedding | 远程 API / 本地 | BAAI/bge-m3 |
| Reranker | 远程 API / 本地 | BAAI/bge-reranker-v2-m3 |

支持 OpenAI 兼容接口，可轻松切换供应商。

## 📦 安装

### 1. 克隆仓库
```bash
git clone <repository-url>
cd MyRAG
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 配置 API Key

支持三种配置方式，优先级从高到低：

**方式一：命令行参数（仅限运行时）**
```bash
python rag_cli.py query -i --api-key ${LLM_API_KEY}
```

**方式二：配置文件（推荐）**
编辑 `config.yaml`，支持以下三种写法：

```yaml
models:
  llm:
    # 1. 直接填写（适合临时测试）
    api_key: "sk-your-actual-api-key"
    
    # 2. 环境变量引用（推荐，安全性高）
    api_key: ${LLM_API_KEY}
    
    # 3. 留空（自动从默认环境变量读取）
    api_key: ""
```

**方式三：环境变量**
```bash
# Windows
set LLM_API_KEY=your-moonshot-key
set EMBEDDING_API_KEY=your-siliconflow-key
set RERANKER_API_KEY=your-siliconflow-key

# Linux/Mac
export LLM_API_KEY=your-moonshot-key
export EMBEDDING_API_KEY=your-siliconflow-key
export RERANKER_API_KEY=your-siliconflow-key
```

> **安全提示**：建议使用环境变量或 `${ENV_VAR}` 语法，避免将真实 API Key 提交到版本控制。

## 🚀 快速开始

### 1. 文档入库
```bash
# 单个文件入库（默认启用多向量策略）
python rag_cli.py ingest --path ./document.pdf --collection my_kb

# 整个目录入库（默认启用多向量策略）
python rag_cli.py ingest --path ./docs --collection my_kb

# 禁用多向量策略
python rag_cli.py ingest --path ./docs --collection my_kb --no-enable-multi-vector

# 自定义小片段大小
python rag_cli.py ingest --path ./docs --collection my_kb --smaller-chunk-size 300
```

### 2. 交互式问答
```bash
# 基础问答
python rag_cli.py query -i --collection my_kb

# 使用自定义配置
python rag_cli.py --config config.yaml query -i --collection my_kb

# 高级 RAG（启用 HyDE 和查询分解）
python rag_cli.py query -i --advanced --hyde --collection my_kb
```

### 3. 知识库管理
```bash
# 列出知识库
python rag_cli.py list

# 查看当前配置
python rag_cli.py config

# 删除知识库
python rag_cli.py delete --collection my_kb
```

## ⚙️ 配置说明

### 配置文件结构
```yaml
# config.yaml
models:
  llm:                         # LLM 配置
    provider: "moonshot"       # 供应商: moonshot, openai
    api_key: ${LLM_API_KEY}    # API Key（支持 ${ENV_VAR} 环境变量语法）
    model: "kimi-k2.5"
    temperature: 1.0
  
  embedding:                   # Embedding 配置
    provider: "siliconflow"
    api_key: ${EMBEDDING_API_KEY}
    model: "BAAI/bge-m3"
  
  reranker:                    # Reranker 配置
    provider: "siliconflow"
    api_key: ${RERANKER_API_KEY}
    model: "BAAI/bge-reranker-v2-m3"
    enabled: true

retrieval:
  top_k: 10                    # 检索文档数
  enable_multi_query: true     # 启用多查询扩展
  enable_reranker: true        # 启用重排序
  rerank_k: 5                  # 重排序后保留数

document:
  chunk_size: 500              # 切分大小
  chunk_overlap: 50            # 重叠大小
  enable_multi_vector: true    # 启用多向量策略（small-to-big）
  smaller_chunk_size: 200      # 小片段大小

chat:
  stream: true                 # 流式输出
  use_history: false           # 使用对话历史
```

### 配置优先级

1. **命令行参数**（最高优先级）
2. **环境变量**（直接设置的环境变量）
3. **config.yaml 配置文件**（支持 `${ENV_VAR}` 语法引用环境变量）
4. **默认值**（最低优先级）

### 环境变量语法

在 `config.yaml` 中，可以使用 `${ENV_VAR_NAME}` 或 `$ENV_VAR_NAME` 语法引用环境变量：

```yaml
models:
  llm:
    # 引用环境变量
    api_key: ${LLM_API_KEY}
    # 或使用简写形式
    api_key: $LLM_API_KEY
    # 如果环境变量不存在，会保留原始字符串并显示警告
```

系统会自动解析这些引用，从环境变量中获取实际值。如果环境变量未设置，会显示警告并保留原始值。

## 🏗️ 项目结构

```
MyRAG/
├── rag_cli.py                  # 命令行入口
├── config.py                   # 配置管理模块
├── config.yaml                 # YAML 配置文件
├── requirements.txt            # 依赖列表
│
├── core/                       # 核心模块
│   ├── __init__.py
│   ├── ocr_utils.py           # OCR 工具
│   ├── text_splitter.py       # 中文文本切分器
│   ├── multi_vector.py        # 多向量策略
│   ├── embeddings.py          # Embedding 封装
│   ├── vectorstore.py         # Chroma 向量数据库
│   ├── pdf_loader.py          # PDF 文档加载器
│   ├── doc_loader.py          # Word 文档加载器
│   └── document_processor.py  # 文档处理主模块
│
├── rag/                        # RAG 高级模块
│   ├── __init__.py
│   ├── llm_generator.py       # LLM 生成
│   ├── reranker.py            # 重排序
│   ├── query_expansion.py     # 查询扩展
│   ├── rrf_fusion.py          # RRF 多路召回融合
│   └── rag_chain.py           # RAG 流程链
│
├── examples/                   # 示例脚本
│   ├── example.py
│   ├── ingest_example.py
│   └── quick_start.py
│
└── docs/                       # 文档目录
```

## 💻 Python API 使用

### 基础用法
```python
from rag.rag_chain import RAGChain

# 创建 RAG 流程链
rag = RAGChain(
    collection_name="my_kb",
    enable_multi_query=True,
    enable_reranker=True
)

# 非流式查询
answer = rag.query("什么是RAG技术？")
print(answer)

# 流式查询
for chunk in rag.stream_query("什么是RAG技术？"):
    print(chunk, end="")
```

### 使用配置
```python
from config import get_config
from rag.rag_chain import RAGChain

# 加载配置
config = get_config("config.yaml")

# 获取配置值
top_k = config.get("retrieval.top_k", 10)
enable_multi_query = config.get("retrieval.enable_multi_query", True)

# 使用配置创建 RAG 链
rag = RAGChain(
    collection_name="my_kb",
    enable_multi_query=enable_multi_query,
    retrieval_top_k=top_k
)
```

### 自定义模型
```python
from rag.llm_generator import RemoteLLM
from rag.reranker import RemoteReranker
from core.embeddings import RemoteEmbeddings

# 自定义 LLM
llm = RemoteLLM(
    provider="openai",
    api_key="your-openai-key",
    model="gpt-4"
)

# 自定义 Embedding
embedding = RemoteEmbeddings(
    provider="siliconflow",
    api_key="your-key",
    model="BAAI/bge-m3"
)

# 自定义 Reranker
reranker = RemoteReranker(
    provider="siliconflow",
    api_key="your-key",
    model="BAAI/bge-reranker-v2-m3"
)
```

## 🔄 多路召回策略详解

### 1. 多查询扩展 (Multi-Query)
将用户查询改写为多个语义相同、表述不同的查询变体，提高召回率。

```python
# 自动启用（如果配置中 enable_multi_query: true）
python rag_cli.py query -i --collection my_kb

# 手动控制
python rag_cli.py query -i --collection my_kb --enable-multi-query
python rag_cli.py query -i --collection my_kb --no-multi-query
```

### 2. HyDE (Hypothetical Document Embeddings)
生成假设性答案文档，用于与真实文档进行相似度比较。

```python
# 使用高级 RAG 链启用 HyDE
python rag_cli.py query -i --collection my_kb --advanced --hyde
```

### 3. 查询分解 (Query Decomposition)
将复杂问题拆分为多个简单子问题，分别检索后综合答案。

```python
# 使用高级 RAG 链启用查询分解
python rag_cli.py query -i --collection my_kb --advanced --enable-decomposition
```

## 🛠️ 高级功能

### 多向量策略

多向量策略（small-to-big）默认启用，会为每个文档生成小片段（默认 200 字符）用于提高检索精度，同时保留完整片段用于生成回答。

```bash
# 默认已启用多向量策略
python rag_cli.py ingest --path ./docs --collection my_kb

# 禁用多向量策略
python rag_cli.py ingest --path ./docs --collection my_kb --no-enable-multi-vector

# 自定义小片段大小
python rag_cli.py ingest --path ./docs --collection my_kb --smaller-chunk-size 300
```

### 对话历史
```bash
# 启用对话历史（多轮对话）
python rag_cli.py query -i --collection my_kb --use-history
```

### 显示参考来源
```bash
# 显示检索到的参考文档
python rag_cli.py query --query "什么是RAG？" --collection my_kb --show-sources
```

## 📊 性能优化建议

| 场景 | 推荐配置 |
|------|---------|
| **快速响应** | `--no-multi-query --no-reranker --top-k 5` |
| **标准质量** | 默认配置（多查询+重排序） |
| **高质量** | `--advanced --hyde --top-k 20 --rerank-k 10` |
| **复杂问题** | `--advanced --enable-decomposition` |

## 🔧 故障排查

### 问题：API Key 错误
```
❌ 错误: 缺少以下 API Key:
   - LLM_API_KEY
```
**解决**：设置环境变量或在 `config.yaml` 中配置 API Key。

### 问题：模块导入错误
```
ModuleNotFoundError: No module named 'langchain'
```
**解决**：安装缺失的依赖 `pip install -r requirements.txt`。

### 问题：CUDA/GPU 错误
**解决**：如需使用本地 GPU 模型，请确保 CUDA 环境正确配置，或使用 CPU 版本。

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request。

## 📮 联系方式

如有问题或建议，请通过 GitHub Issues 联系。
