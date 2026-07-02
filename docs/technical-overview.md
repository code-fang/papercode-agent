# PaperCode Agent 技术文档

## 1. 项目定位

PaperCode Agent 是一个面向科研论文与源码理解的 AI Agent 项目。它的核心目标是帮助用户在同一个工作区中联合阅读论文、源码、项目文档和实验信息，并围绕“论文中的方法在代码哪里实现”“某个模块对应论文中的哪个设计”等问题给出有证据支撑的回答。

项目重点展示以下技术能力：

- 多源 RAG：论文、源码、README、配置、日志和实验结果的联合检索。
- LangGraph 编排：问题分类、条件路由、检索、证据合并、回答生成、答案验证和查询改写。
- 工具调用：将论文检索、源码检索、文档检索、日志检索封装为可调用工具。
- 向量检索：支持本地 embedding、ChromaDB 持久化向量库和 BM25 + Vector 融合检索。
- LLM 接入：支持 DeepSeek 进行回答生成和工具调用式 Agent 实验。
- 前端展示：React 工作台展示项目文件树、AI 对话、LangGraph 流程图和证据面板。

一句话概括：

> PaperCode Agent 是一个面向科研代码理解的多源 RAG + LangGraph Agent，它把论文概念、源码实现和项目证据连接起来，让回答可以追溯到具体论文页码、代码文件和行号。

## 2. 总体架构

项目整体可以分为七层：

```text
输入资料层
  -> Ingestion 解析层
  -> RetrievalDocument 统一格式层
  -> RAG 索引与检索层
  -> LangGraph 编排层
  -> LLM / 工具调用层
  -> API / CLI / 前端交互层
```

### 2.1 输入资料层

系统支持的输入包括：

- 论文 PDF
- Python 源码项目
- README、requirements、LICENSE 等项目文档
- 日志、脚本和实验结果文件
- 配置文件和归档文件

典型示例：

```text
HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf
powerful-gnns-master/
  main.py
  util.py
  models/graphcnn.py
  models/mlp.py
  README.md
  requirements.txt
```

### 2.2 Ingestion 解析层

相关模块：

```text
src/papercode_agent/ingestion/
```

核心文件：

- `scanner.py`：扫描项目目录并按文件类型分类。
- `paper_parser.py`：解析 PDF 论文，生成论文 chunk。
- `code_parser.py`：基于 Python AST 解析源码，生成类/函数级代码 chunk。
- `doc_parser.py`：解析 README、配置、许可证等文档。
- `log_parser.py`：解析日志、脚本和实验结果。
- `project_loader.py`：统一调度项目解析、索引构建和持久化写入。

解析结果会转成不同类型的 chunk：

```text
PaperChunk
CodeChunk
DocChunk
LogChunk
```

这些 chunk 会保留来源信息，例如：

```text
论文：paper_id, page, chunk_id, text
代码：file_path, symbol_name, symbol_type, start_line, end_line, text
文档：file_path, section, text
日志：file_path, line_start, line_end, text
```

这些元数据是后续“可追溯回答”的基础。

## 3. RAG 实现

RAG 是项目的核心能力。它不是简单地把文档塞给 LLM，而是经过结构化解析、统一文档格式、混合检索、可选重排和证据验证。

### 3.1 RetrievalDocument 统一格式

相关文件：

```text
src/papercode_agent/retrieval/hybrid_retriever.py
```

不同来源的 chunk 会被统一成：

```python
RetrievalDocument
```

核心字段：

```text
source_type  来源类型：paper / code / doc / log
source_id    唯一 ID
text         用于展示和回答的正文
metadata     页码、文件路径、函数名、行号等元信息
search_text  可选的增强检索文本
```

为什么需要这个结构？

- 论文、代码、日志的原始结构不同。
- 检索系统需要统一输入格式。
- 回答系统需要保留证据来源。
- 前端需要展示文件路径、页码、函数名、行号。

例如代码 chunk 会增强 `search_text`：

```text
symbol_name
symbol_type
file_path
code text
```

这样用户搜索函数名、模块名或论文术语时，更容易命中对应代码。

### 3.2 BM25 关键词检索

相关文件：

```text
src/papercode_agent/indexing/bm25_index.py
```

BM25 用于关键词精确匹配，适合处理：

- 函数名
- 类名
- 模块名
- 论文术语
- 参数名
- 文件名

项目中的 BM25 会：

1. 对文档文本分词。
2. 统计词频和文档频率。
3. 计算 BM25 分数。
4. 将最高分归一化到 1.0。

它对科研代码理解很重要，因为很多问题依赖精确符号，例如：

```text
GraphCNN
graph_pooling
learn_eps
__preprocess_graphpool
```

### 3.3 向量检索

相关文件：

```text
src/papercode_agent/indexing/vector_index.py
src/papercode_agent/indexing/embedding_factory.py
```

项目支持两类 embedding：

```text
local_hashing  默认轻量 embedding，用于学习和测试
qwen3_local    本地 Qwen3-Embedding-0.6B，用于真实语义检索
```

本地内存向量检索流程：

```text
query -> embed_query()
document -> embed_documents()
计算 cosine similarity
按相似度排序
返回 VectorSearchResult
```

向量检索解决的问题是：

- 用户问题与源码文本不完全同词。
- 论文表达和代码实现命名不一致。
- 希望通过语义接近找到候选证据。

### 3.4 HybridRetriever 融合检索

相关文件：

```text
src/papercode_agent/retrieval/hybrid_retriever.py
```

`HybridRetriever` 会同时执行：

```text
BM25 检索
Vector 检索
```

然后融合分数：

```text
final_score = 0.6 * bm25_score + 0.4 * vector_score
```

设计原因：

- BM25 对函数名、类名、关键词更稳。
- Vector 对语义相似表达更友好。
- 融合后兼顾精确匹配和语义召回。

当前权重更偏向 BM25，这符合论文源码理解场景，因为源码定位经常依赖明确符号。

### 3.5 ChromaDB 持久化向量库

相关文件：

```text
src/papercode_agent/indexing/chroma_index.py
src/papercode_agent/ingestion/project_loader.py
```

ChromaDB 在项目中承担三件事：

1. 保存 chunk 文本。
2. 保存 chunk 对应的 embedding 向量。
3. 根据 query embedding 做向量近邻搜索。

建立持久化索引时：

```text
解析项目资料
-> 转成 RetrievalDocument
-> embedding_model.embed_documents()
-> ChromaVectorIndex.upsert()
-> 写入 chroma.sqlite3
-> 写 manifest.json
```

典型命令：

```powershell
python -m papercode_agent.main index-project `
  D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master `
  --pdf-path D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf `
  --persist `
  --collection-name powerful_gnns
```

查询时：

```text
query -> embedding
-> ChromaDB vector search
-> 取回相近 chunk
-> 同时对 Chroma 文本做 BM25
-> 融合 Chroma vector score 和 BM25 score
```

### 3.6 Reranker 重排

相关文件：

```text
src/papercode_agent/retrieval/reranker.py
```

Reranker 发生在检索之后、证据进入 LangGraph 之前。

流程：

```text
BM25 + Vector 召回候选 evidence
-> Qwen3 Reranker 对 query/evidence pair 打分
-> 每个 source_type 内部重新排序
-> 返回 top-k evidence
```

默认不启用：

```text
PAPERCODE_RERANKER_PROVIDER=none
```

启用方式：

```powershell
$env:PAPERCODE_RERANKER_PROVIDER="qwen3_local"
$env:PAPERCODE_RERANKER_MODEL="Qwen/Qwen3-Reranker-0.6B"
```

Reranker 的作用不是“找更多文档”，而是提高候选证据的排序质量。

## 4. 检索工具层

相关文件：

```text
src/papercode_agent/tools/retrieval_tools.py
```

系统封装了以下检索工具：

```python
paper_search_tool()
code_search_tool()
doc_search_tool()
log_search_tool()
hybrid_search_tool()
```

工具输出统一为：

```python
Evidence
```

Evidence 结构包含：

```text
source_type
source_id
text
score
paper_id / page / chunk_id
file_path / symbol_name / start_line / end_line
```

这些工具既可以被 LangGraph 节点调用，也可以被 DeepSeek 工具调用 Agent 使用。

## 5. LangGraph 编排

相关文件：

```text
src/papercode_agent/graph/builder.py
src/papercode_agent/graph/nodes.py
src/papercode_agent/graph/state.py
```

项目的主图是：

```python
build_refining_answer_graph()
```

核心流程：

```text
START
-> classify_question
-> make_plan
-> select_retrieval_node
-> retrieve_paper / retrieve_code / retrieve_mixed / no_retrieval
-> merge_evidence
-> generate_answer
-> verify_answer
-> END 或 refine_query
```

### 5.1 AgentState

LangGraph 中传递的不是普通聊天消息，而是一个状态字典：

```python
AgentState
```

关键字段：

```text
user_question
question_type
plan
selected_retriever
pdf_path
project_path
top_k
paper_evidence
code_evidence
doc_evidence
log_evidence
merged_evidence
final_answer
verification_result
search_query
retry_count
use_llm
```

每个节点读取旧 state，追加或更新字段，再传给下一个节点。

### 5.2 问题分类

节点：

```python
classify_question
```

支持的问题类型：

```text
paper_question
code_question
paper_code_alignment
experiment_question
project_overview
debug_question
system_question
chitchat_question
unknown
```

### 5.3 条件路由

节点：

```python
select_retrieval_node
```

路由规则：

```text
paper_question        -> retrieve_paper
code_question         -> retrieve_code
paper_code_alignment  -> retrieve_mixed
project_overview      -> retrieve_mixed
experiment_question   -> retrieve_mixed
debug_question        -> retrieve_mixed
system/chitchat       -> no_retrieval
```

这样系统不会对所有问题都做 RAG。比如“你是谁？”会走 `no_retrieval`。

### 5.4 证据合并

节点：

```python
merge_evidence
```

作用：

- 合并 paper/code/doc/log evidence。
- 根据来源信息去重。
- 按 score 降序排序。
- 写入 `merged_evidence`。

### 5.5 回答生成

节点：

```python
generate_answer
```

支持两种回答生成方式：

```text
默认：AnswerGenerator 模板生成
可选：LLMAnswerGenerator + DeepSeek
```

是否启用 LLM 由配置控制：

```text
PAPERCODE_USE_LLM=true/false
```

### 5.6 证据充分性验证

相关文件：

```text
src/papercode_agent/generation/verifier.py
```

节点：

```python
verify_answer
```

当前验证器是规则型验证器 `AnswerVerifier`。

它根据问题类型判断需要哪些证据：

```text
paper_question        需要 paper evidence
code_question         需要 code evidence
paper_code_alignment  需要 paper + code evidence
experiment_question   需要 doc 或 log evidence
debug_question        需要 code 或 log evidence
system/chitchat       不需要 RAG evidence
```

返回：

```python
VerificationResult(
    is_supported=...,
    missing_evidence=...,
    need_more_evidence=...,
    confidence=...,
)
```

当前判断标准较朴素，主要判断“对应类型证据是否存在”。后续可以升级为 LLM verifier 或 NLI/entailment verifier。

### 5.7 查询改写与重试

节点：

```python
refine_query
```

触发条件：

```text
verification_result.need_more_evidence == True
retry_count < 2
```

触发后：

```text
更新 search_query
retry_count + 1
回到 select_retrieval_node
重新检索
```

这形成了一个基础的自修正 RAG loop。

## 6. DeepSeek 与工具调用

相关文件：

```text
src/papercode_agent/llm/deepseek_client.py
src/papercode_agent/llm/deepseek_tool_agent.py
src/papercode_agent/tools/langgraph_retrieval_tools.py
```

项目中 LLM 有两种使用方式：

### 6.1 证据增强回答

LangGraph 中的 `generate_answer` 可以在 `PAPERCODE_USE_LLM=true` 时调用 DeepSeek，根据 evidence 生成更自然的回答。

### 6.2 工具调用式 Agent

DeepSeek 可以选择调用工具：

```text
search_paper
search_code
search_docs
search_logs
```

这展示了 Tool Calling 能力，但项目仍然保持“先检索证据，再回答”的 RAG 安全边界。

## 7. API 与 CLI

### 7.1 FastAPI

相关文件：

```text
src/papercode_agent/api/app.py
src/papercode_agent/api/schemas.py
```

主要接口：

```text
GET  /health
GET  /settings
POST /chat
POST /projects/files
POST /projects/summary
POST /projects/index
```

其中 `/chat` 会调用 LangGraph 主流程。

### 7.2 CLI

相关文件：

```text
src/papercode_agent/main.py
```

主要命令：

```text
scan
ask-paper
ask-code
ask-alignment
plan
graph-chat
llm-test
agent-chat
index-project
```

CLI 适合调试、演示和教学；API 适合前端和服务化。

## 8. 前端工作台

相关目录：

```text
frontend/
```

技术栈：

```text
React
TypeScript
Tailwind CSS
Vite
Playwright
```

前端三栏布局：

```text
左侧：项目文件树
中间：AI 对话 + LangGraph 流程图
右侧：证据面板
```

前端可以展示：

- API 在线状态
- 运行配置
- 项目文件分类
- LangGraph 节点流转
- AI 回答
- evidence 来源、分数、页码、文件路径和行号

这让项目从命令行 Demo 变成了可交互的研究助手原型。

## 9. 配置体系

相关文件：

```text
src/papercode_agent/config.py
.env.example
```

关键配置：

```text
DEEPSEEK_API_KEY
PAPERCODE_USE_LLM
PAPERCODE_EMBEDDING_PROVIDER
PAPERCODE_EMBEDDING_MODEL
PAPERCODE_VECTOR_STORE
PAPERCODE_VECTOR_COLLECTION_NAME
PAPERCODE_RERANKER_PROVIDER
PAPERCODE_RERANKER_MODEL
LANGSMITH_TRACING
LANGSMITH_PROJECT
LANGSMITH_API_KEY
```

默认配置偏向本地可测试：

```text
local_hashing embedding
reranker disabled
LLM disabled unless explicitly enabled
```

真实展示时可以启用：

```text
Qwen3 Embedding
ChromaDB
Qwen3 Reranker
DeepSeek
LangSmith
```

## 10. LangSmith Trace

相关文件：

```text
src/papercode_agent/graph/tracing.py
```

项目支持给 LangGraph 运行附加 trace metadata。

启用方式：

```powershell
$env:LANGSMITH_TRACING="true"
$env:LANGSMITH_PROJECT="papercode-agent"
$env:LANGSMITH_API_KEY="your-api-key"
```

用于观察：

- 图运行路径
- 节点输入输出
- 调用耗时
- 失败位置
- 调试 Agent 行为

## 11. 测试与质量保障

项目使用：

```text
pytest
ruff
Playwright
```

测试覆盖：

- 文件扫描
- PDF 解析
- 代码解析
- 文档和日志解析
- BM25 索引
- 向量索引
- ChromaDB 读写
- 检索工具
- Reranker 逻辑
- LangGraph 节点和流程
- FastAPI 接口
- DeepSeek client 的 mock 测试
- 前端构建和浏览器布局检查

最近一次后端测试结果：

```text
151 passed, 1 warning
```

## 12. 当前边界与可改进方向

### 12.1 当前边界

- 证据充分性验证目前主要基于规则，而不是深度语义判断。
- 自动化测试中不直接调用真实 LLM，避免依赖 API key 和网络状态。
- Markdown 文档解析还是较轻量，尚未做到复杂章节层级理解。
- 当前主要支持 Python 源码解析。
- RAG 排序质量依赖 embedding / reranker 配置。

### 12.2 后续改进方向

可以继续增强：

- LLM verifier：让模型判断 answer 是否真正被 evidence 支撑。
- 更强的 query rewrite：根据缺失证据类型生成更好的检索词。
- 多语言代码解析：支持 JavaScript、C++、Jupyter Notebook。
- 代码调用图：结合 AST 或静态分析构建函数调用关系。
- 更完整的实验理解：解析训练脚本、参数、结果表格和日志曲线。
- 真实部署：前端部署到 Vercel，后端部署到云服务。
- 用户上传文件：从路径输入升级为浏览器上传。

## 13. 项目亮点总结

PaperCode Agent 的技术亮点包括：

1. **多源 RAG**  
   不只检索文本，还联合论文、源码、文档和日志。

2. **结构化 Evidence**  
   每条证据保留页码、文件路径、函数名和行号，回答可追溯。

3. **BM25 + Vector 融合检索**  
   同时利用关键词精确匹配和语义相似度。

4. **ChromaDB 持久化索引**  
   支持提前建立向量库，避免每次提问重新解析和嵌入。

5. **可选 Reranker**  
   使用 Qwen3 Reranker 对候选证据重新排序。

6. **LangGraph 条件路由**  
   根据问题类型选择不同检索路径，而不是所有问题都盲目 RAG。

7. **查询改写重试机制**  
   当证据不足时自动 refine query 并重新检索。

8. **DeepSeek 工具调用实验**  
   展示 LLM 如何选择检索工具。

9. **前端可视化工作台**  
   用户可以直观看到文件树、对话、证据和 LangGraph 流程。

10. **测试驱动开发**  
    项目模块清晰，核心能力均有测试覆盖。

## 14. 推荐演示流程

推荐用于作品集展示的演示顺序：

1. 启动后端：

```powershell
python -m uvicorn papercode_agent.api.app:app --host 127.0.0.1 --port 8000
```

2. 启动前端：

```powershell
cd frontend
npm run dev
```

3. 打开：

```text
http://127.0.0.1:5173
```

4. 输入：

```text
论文 PDF: D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf
源码项目: D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master
```

5. 点击：

```text
扫描
建索引
```

6. 提问：

```text
论文中的 graph pooling 在代码哪里实现？
```

7. 展示：

- LangGraph 流程图中经过的节点。
- 右侧 evidence 面板。
- 回答中的论文依据和代码依据。
- 代码文件和行号。

## 15. 结论

PaperCode Agent 是一个较完整的 AI Agent 工程实践项目。它覆盖了从数据解析、RAG 检索、向量数据库、LangGraph 编排、工具调用、LLM 生成、证据验证到前端可视化的完整链路。

该项目适合作为展示以下能力的作品：

- RAG 系统设计
- LangGraph Agent 编排
- LLM 工具调用
- 向量数据库应用
- FastAPI 服务化
- React 前端工程
- 测试驱动开发
- AI 工程产品化表达

