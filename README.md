# PaperCode Agent

PaperCode Agent is a learning-oriented research project assistant. It connects
paper text, source code, and project documents so a user can ask evidence-based
questions about a research codebase.

The current implementation is an MVP prototype for the project plan in
`papercode_agent_project_plan.md`. It focuses on a local, readable workflow
before adding heavier indexing, vector search, web UI, or deployment features.

## Portfolio Highlights

PaperCode Agent demonstrates a full local RAG agent stack for research-code
understanding:

- Multi-source RAG over papers, source code, README/config files, scripts, logs,
  and experiment results.
- LangGraph orchestration for classification, routing, retrieval, evidence
  merging, answer generation, verification, and query refinement.
- DeepSeek tool calling with focused retrieval tools:
  `search_paper`, `search_code`, `search_docs`, and `search_logs`.
- Qwen3 local embeddings, optional Qwen3 reranking, and ChromaDB persistent
  vector storage.
- LangSmith tracing metadata for graph runs.
- Read-only safety boundary: the agent explains project files but does not
  modify user code.

## Tech Stack

- Python 3.11
- FastAPI
- LangGraph
- LangSmith
- DeepSeek API
- Qwen3-Embedding / Qwen3-Reranker
- ChromaDB
- PyMuPDF
- React / TypeScript / Tailwind / Vite
- pytest / ruff

## Current Capabilities

- Scan a project folder and classify files as paper, code, doc, config, script,
  log, result, or archive.
- Parse PDF papers with PyMuPDF into page/chunk evidence.
- Parse Python source code with `ast` into class/function-level code chunks.
- Parse project documents such as `README.md`, `requirements.txt`, and license
  files.
- Parse experiment logs, shell scripts, and CSV results into retrievable chunks.
- Build a local in-memory BM25 index for searchable chunks.
- Build a local in-memory vector index with deterministic hashing embeddings.
- Persist project vectors to a local ChromaDB database when requested, including
  a manifest file that records index metadata.
- Read retrieval results directly from a configured ChromaDB collection and fuse
  Chroma vector matches with BM25 matches over persisted text.
- Optionally rerank retrieved evidence with a local Qwen3 reranker.
- Retrieve paper, code, document, and log chunks through BM25-based retrievers.
- Use a first-pass `HybridRetriever` to normalize multi-source retrieval results
  and fuse BM25/vector scores before they become graph evidence.
- Load runtime settings from environment variables for DeepSeek, embedding, and
  vector store configuration.
- Optionally enhance evidence-grounded answers with DeepSeek when
  `PAPERCODE_USE_LLM=true`.
- Distinguish task-oriented RAG questions, system identity/capability questions,
  casual chat, and unknown questions before retrieval starts.
- Demonstrate a LangGraph `ToolNode` loop where an agent message requests the
  retrieval tool and the graph turns the tool result into a final answer.
- Run a DeepSeek tool-calling agent that can choose focused retrieval tools
  through OpenAI-compatible function calling.
- Manually verify the configured DeepSeek client through the `llm-test` CLI
  command.
- Inspect safe runtime settings through `/settings` and override `use_llm` per
  `/chat` request.
- Run a LangGraph workflow for question classification, planning, conditional
  retrieval, evidence merging, answer generation, answer verification, and
  query refinement.
- Attach LangSmith trace metadata to LangGraph CLI/API runs when LangSmith
  tracing is enabled in the environment.
- Provide CLI commands for scanning, paper search, code search, paper-code
  alignment, planning, and graph-based question answering.
- Provide FastAPI endpoints for health checks, chat, project file listing,
  project summary, and lightweight project indexing.
- Provide a React workspace UI with a project file tree, paper/code evidence
  viewer, and AI chat panel.

## Project Status

Implemented phases:

- Phase 0: project initialization
- Phase 1: project file scanner
- Phase 2: simplified paper parsing and retrieval
- Phase 3: simplified code parsing and retrieval
- Phase 4: basic LangGraph workflow
- Phase 5/6: early paper-code alignment, evidence merge, verification, and
  query refinement
- Phase 7: FastAPI service endpoints for chat, file listing, summary, and
  lightweight indexing
- First RAG indexing task: reusable BM25 index layer for local retrieval
- First hybrid retrieval task: normalized multi-source retrieval result format
- First vector retrieval task: local vector index and BM25/vector score fusion
- First LLM integration task: DeepSeek client and configurable LLM answer
  generation
- First LLM validation task: guarded `llm-test` CLI command
- First LangGraph tool-calling task: retrieval tool wrapped for `ToolNode`
- First DeepSeek tool-calling task: guarded `agent-chat` CLI command
- First persistent vector database task: local ChromaDB write path for parsed
  project assets
- First persistent vector retrieval task: ChromaDB read path for retrieval tools
- First index manifest task: manifest JSON for persisted project collections
- First LangSmith tracing task: traced LangGraph CLI/API invocations
- First reranker task: optional Qwen3 local reranker over retrieved evidence

Not implemented yet:

- Real LLM calls in automated tests
- Markdown section-level parsing
- Hosted web deployment

## Setup

Use Python 3.11 or newer.

```powershell
cd D:\Python_VSCode\PaperCode_Agent\papercode_agent
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

To enable local Qwen3 embeddings, install the optional embedding dependencies:

```powershell
pip install -e ".[dev,embeddings]"
```

Then set:

```powershell
$env:PAPERCODE_EMBEDDING_PROVIDER="qwen3_local"
$env:PAPERCODE_EMBEDDING_MODEL="Qwen/Qwen3-Embedding-0.6B"
```

The default `local_hashing` provider stays fast and deterministic for tests.
The `qwen3_local` provider is intended for real local RAG runs and may take
time to load the model on first use.

To enable local Qwen3 reranking, set:

```powershell
$env:PAPERCODE_RERANKER_PROVIDER="qwen3_local"
$env:PAPERCODE_RERANKER_MODEL="Qwen/Qwen3-Reranker-0.6B"
```

The default reranker provider is `none`, which keeps tests and quick CLI runs
fast. Enable reranking for quality-focused demo runs.

To enable local ChromaDB persistence, install the optional vector store
dependency:

```powershell
pip install -e ".[dev,embeddings,vectorstore]"
```

The default persistence directory is:

```text
data/indexes/chroma
```

To query an existing Chroma collection instead of rebuilding an in-memory vector
index, set:

```powershell
$env:PAPERCODE_VECTOR_STORE="chroma"
$env:PAPERCODE_VECTOR_COLLECTION_NAME="powerful_gnns"
```

To enable LangSmith tracing for LangGraph CLI/API runs, set:

```powershell
$env:LANGSMITH_TRACING="true"
$env:LANGSMITH_PROJECT="papercode-agent"
$env:LANGSMITH_API_KEY="your-langsmith-api-key"
```

Run tests:

```powershell
pytest
```

The latest local verification result was:

```text
151 passed, 1 warning
```

The warning comes from FastAPI/Starlette's test client dependency and does not
block the current MVP.

## CLI Usage

Show commands:

```powershell
python -m papercode_agent.main --help
```

Scan a project folder:

```powershell
python -m papercode_agent.main scan D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master
```

Search a paper PDF:

```powershell
python -m papercode_agent.main ask-paper D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf "graph neural networks expressive power"
```

Search source code:

```powershell
python -m papercode_agent.main ask-code D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master "GraphCNN"
```

Search paper and code evidence together:

```powershell
python -m papercode_agent.main ask-alignment D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master "graph pooling"
```

Show question classification and retrieval plan:

```powershell
python -m papercode_agent.main plan "论文中的 graph pooling 在代码哪里实现？"
```

Run the LangGraph workflow:

```powershell
python -m papercode_agent.main graph-chat D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master "论文中的 graph pooling 在代码哪里实现？"
```

Manually verify the configured DeepSeek client:

```powershell
python -m papercode_agent.main llm-test "Hello, DeepSeek"
```

Let DeepSeek decide whether to call the retrieval tool:

```powershell
python -m papercode_agent.main agent-chat D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master "Where is graph pooling implemented?" --top-k 3 --show-tool-calls
```

This command follows the same safety switch as the rest of the project. With
`PAPERCODE_USE_LLM=false`, it prints a disabled-mode response and does not call
the DeepSeek API. Set `PAPERCODE_USE_LLM=true` and `DEEPSEEK_API_KEY` only when
you intentionally want to make a real API request.

`graph-chat` and `agent-chat` are intentionally different:

- `graph-chat` uses the project's deterministic LangGraph workflow: classify,
  plan, retrieve, merge evidence, answer, verify, and refine.
- `agent-chat` asks DeepSeek to decide whether to call focused retrieval tools:
  `search_paper`, `search_code`, `search_docs`, and `search_logs`.

Build a local project index summary:

```powershell
python -m papercode_agent.main index-project D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master --pdf-path D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf
```

Persist project vectors to ChromaDB:

```powershell
python -m papercode_agent.main index-project D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master --pdf-path D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf --persist --collection-name powerful_gnns
```

The persisted index writes Chroma vectors and a manifest file under
`data/indexes/projects/<collection>/manifest.json`.

Recommended portfolio demo:

```powershell
$env:PAPERCODE_VECTOR_STORE="chroma"
$env:PAPERCODE_VECTOR_COLLECTION_NAME="powerful_gnns"
$env:PAPERCODE_USE_LLM="true"
$env:PAPERCODE_RERANKER_PROVIDER="qwen3_local"

python -m papercode_agent.main agent-chat `
  D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf `
  D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master `
  "Where is graph pooling implemented?" `
  --top-k 3 `
  --show-tool-calls
```

If PowerShell prints garbled Unicode for paper text, run:

```powershell
$env:PYTHONIOENCODING="utf-8"
```

## FastAPI Usage

Start the API server:

```powershell
python -m uvicorn papercode_agent.api.app:app --reload
```

Check health:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

Inspect safe runtime settings:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/settings
```

The response reports whether `DEEPSEEK_API_KEY` is configured, but it never
returns the key value.

List project files:

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/projects/files `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"project_path":"D:\\Python_VSCode\\PaperCode_Agent\\powerful-gnns-master"}'
```

Prepare a lightweight retrieval index summary:

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/projects/index `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"project_path":"D:\\Python_VSCode\\PaperCode_Agent\\powerful-gnns-master","pdf_path":"D:\\Python_VSCode\\PaperCode_Agent\\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf"}'
```

Persist vectors through the API:

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/projects/index `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"project_path":"D:\\Python_VSCode\\PaperCode_Agent\\powerful-gnns-master","pdf_path":"D:\\Python_VSCode\\PaperCode_Agent\\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf","persist":true,"collection_name":"powerful_gnns"}'
```

Ask the LangGraph workflow through `/chat`:

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/chat `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"question":"论文中的 graph pooling 在代码哪里实现？","project_path":"D:\\Python_VSCode\\PaperCode_Agent\\powerful-gnns-master","pdf_path":"D:\\Python_VSCode\\PaperCode_Agent\\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf","top_k":3,"use_llm":false}'
```

## Web UI Usage

The frontend lives in `frontend/` and expects the FastAPI service on
`http://127.0.0.1:8000`.

Start the API:

```powershell
python -m uvicorn papercode_agent.api.app:app --host 127.0.0.1 --port 8000
```

Start the React UI in another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

The page provides a three-column research workspace:

- project paper/code/document file tree
- document/code evidence viewer
- AI chat panel for LangGraph-backed questions

## Main Workflow

The main LangGraph workflow currently follows this shape:

```text
START
  -> classify_question
  -> make_plan
  -> conditional retrieval route
      -> retrieve_paper
      -> retrieve_code
      -> retrieve_docs
      -> retrieve_logs
      -> retrieve_mixed
      -> no_retrieval
  -> merge_evidence
  -> generate_answer
  -> verify_answer
  -> refine_query when evidence is insufficient
  -> END
```

The graph state carries fields such as:

- `user_question`
- `question_type`
- `plan`
- `paper_evidence`
- `code_evidence`
- `doc_evidence`
- `log_evidence`
- `merged_evidence`
- `final_answer`
- `verification_result`
- `search_query`
- `retry_count`

## Package Layout

```text
src/papercode_agent/
|-- api/
|   |-- app.py
|   `-- schemas.py
|-- generation/
|   |-- answer_generator.py
|   |-- llm_answer_generator.py
|   `-- verifier.py
|-- graph/
|   |-- builder.py
|   |-- nodes.py
|   |-- state.py
|   |-- tool_builder.py
|   `-- tracing.py
|-- indexing/
|   |-- bm25_index.py
|   |-- chroma_index.py
|   |-- embedding_factory.py
|   |-- manifest.py
|   `-- vector_index.py
|-- ingestion/
|   |-- code_parser.py
|   |-- doc_parser.py
|   |-- log_parser.py
|   |-- paper_parser.py
|   |-- project_loader.py
|   `-- scanner.py
|-- llm/
|   |-- deepseek_client.py
|   `-- deepseek_tool_agent.py
|-- retrieval/
|   |-- code_retriever.py
|   |-- doc_retriever.py
|   |-- hybrid_retriever.py
|   |-- log_retriever.py
|   |-- paper_retriever.py
|   `-- reranker.py
|-- tools/
|   |-- langgraph_retrieval_tools.py
|   `-- retrieval_tools.py
`-- main.py
```

## Learning Roadmap

Next recommended steps:

1. Add a guarded integration test for real DeepSeek calls.
2. Fill in `examples/sample_questions.md`.
3. Add a small demo UI for portfolio presentation.
4. Add richer language/code parser support.

## Safety Boundary

The MVP is read-only. It scans, parses, retrieves, and explains project files,
but it does not modify user source code. Any future code modification feature
should require explicit human approval.
