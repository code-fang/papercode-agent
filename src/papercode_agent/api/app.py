from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from papercode_agent.ingestion.project_loader import (
    build_persistent_project_index,
    build_project_index_summary,
    summarize_project_files,
)
from papercode_agent.ingestion.scanner import ProjectScanner
from papercode_agent.config import load_settings
from papercode_agent.api.schemas import (
    ChatRequest,
    ChatResponse,
    ProjectFilesRequest,
    ProjectFilesResponse,
    ProjectFileItem,
    ProjectIndexRequest,
    ProjectIndexResponse,
    ProjectSummaryRequest,
    ProjectSummaryResponse,
    SettingsResponse,
)
from papercode_agent.graph.builder import build_refining_answer_graph
from papercode_agent.graph.tracing import invoke_graph


app = FastAPI(title="PaperCode Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/settings", response_model=SettingsResponse)
def settings() -> SettingsResponse:
    """Return safe runtime settings without exposing secrets."""
    loaded_settings = load_settings()

    return SettingsResponse(
        llm_provider=loaded_settings.llm_provider,
        deepseek_base_url=loaded_settings.deepseek_base_url,
        deepseek_chat_model=loaded_settings.deepseek_chat_model,
        deepseek_api_key_configured=bool(loaded_settings.deepseek_api_key),
        embedding_provider=loaded_settings.embedding_provider,
        reranker_provider=loaded_settings.reranker_provider,
        reranker_model=loaded_settings.reranker_model,
        vector_store=loaded_settings.vector_store,
        vector_db_dir=loaded_settings.vector_db_dir.as_posix(),
        vector_collection_name=loaded_settings.vector_collection_name,
        langsmith_tracing=loaded_settings.langsmith_tracing,
        langsmith_project=loaded_settings.langsmith_project,
        use_llm=loaded_settings.use_llm,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Run the LangGraph QA workflow for one user question."""
    graph = build_refining_answer_graph()
    initial_state: dict[str, object] = {
        "user_question": request.question,
        "top_k": request.top_k,
    }

    if request.pdf_path:
        initial_state["pdf_path"] = request.pdf_path

    if request.project_path:
        initial_state["project_path"] = request.project_path

    if request.use_llm is not None:
        initial_state["use_llm"] = request.use_llm

    state = invoke_graph(
        graph=graph,
        state=initial_state,
        run_name="papercode.api_chat",
        metadata={
            "entrypoint": "api",
            "has_project_path": bool(request.project_path),
            "has_pdf_path": bool(request.pdf_path),
        },
    )
    default_use_llm = load_settings().use_llm

    return ChatResponse(
        answer=state.get("final_answer", ""),
        question_type=state.get("question_type", "unknown"),
        plan=state.get("plan", []),
        evidence=state.get("merged_evidence", []),
        verification=state.get("verification_result", {}),
        search_query=state.get("search_query"),
        retry_count=int(state.get("retry_count", 0)),
        use_llm=bool(state.get("use_llm", default_use_llm)),
    )


@app.post("/projects/files", response_model=ProjectFilesResponse)
def list_project_files(request: ProjectFilesRequest) -> ProjectFilesResponse:
    """Scan a project directory and return classified files."""
    project_path = _validate_project_path(request.project_path)
    scanner = ProjectScanner()
    files = scanner.scan(project_path)

    items = [
        ProjectFileItem(
            path=project_file.path.relative_to(project_path).as_posix(),
            file_type=project_file.file_type,
        )
        for project_file in files
    ]

    return ProjectFilesResponse(files=items)


@app.post("/projects/summary", response_model=ProjectSummaryResponse)
def summarize_project(request: ProjectSummaryRequest) -> ProjectSummaryResponse:
    """Scan a project directory and summarize file types."""
    project_path = _validate_project_path(request.project_path)
    summary = summarize_project_files(project_path)

    return ProjectSummaryResponse(
        total_files=summary.total_files,
        file_type_counts=summary.file_type_counts,
    )


@app.post("/projects/index", response_model=ProjectIndexResponse)
def index_project(request: ProjectIndexRequest) -> ProjectIndexResponse:
    """Parse project assets into chunks ready for retrieval/indexing."""
    if not request.project_path and not request.pdf_path:
        raise HTTPException(
            status_code=400,
            detail="project_path or pdf_path is required.",
        )

    project_path = (
        _validate_project_path(request.project_path) if request.project_path else None
    )
    pdf_path = _validate_pdf_path(request.pdf_path) if request.pdf_path else None

    if request.persist:
        summary = build_persistent_project_index(
            project_path=project_path,
            pdf_path=pdf_path,
            collection_name=request.collection_name,
        )
    else:
        summary = build_project_index_summary(
            project_path=project_path,
            pdf_path=pdf_path,
        )

    return ProjectIndexResponse(
        total_files=summary.total_files,
        file_type_counts=summary.file_type_counts,
        paper_chunks=summary.paper_chunks,
        code_chunks=summary.code_chunks,
        doc_chunks=summary.doc_chunks,
        log_chunks=summary.log_chunks,
        indexed_sources=summary.indexed_sources,
        persisted_vectors=summary.persisted_vectors,
        manifest_path=summary.manifest_path,
    )


def _validate_project_path(project_path: str) -> Path:
    path = Path(project_path)

    if not path.exists():
        raise HTTPException(status_code=400, detail=f"Project path does not exist: {path}")

    if not path.is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"Project path is not a directory: {path}",
        )

    return path


def _validate_pdf_path(pdf_path: str) -> Path:
    path = Path(pdf_path)

    if not path.exists():
        raise HTTPException(status_code=400, detail=f"PDF path does not exist: {path}")

    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail=f"Expected a PDF file: {path}")

    return path
