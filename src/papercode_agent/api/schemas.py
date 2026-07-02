from pydantic import BaseModel, Field

from papercode_agent.graph.state import QuestionType


class ChatRequest(BaseModel):
    """Request body for graph-based paper-code QA."""

    question: str = Field(..., min_length=1)
    pdf_path: str | None = None
    project_path: str | None = None
    top_k: int = Field(default=3, ge=1, le=20)
    use_llm: bool | None = None


class ChatResponse(BaseModel):
    """Response body returned by the graph-based QA endpoint."""

    answer: str
    question_type: QuestionType
    plan: list[str]
    evidence: list[dict[str, object]]
    verification: dict[str, object]
    search_query: str | None = None
    retry_count: int = 0
    use_llm: bool


class SettingsResponse(BaseModel):
    """Safe runtime settings returned by the API."""

    llm_provider: str
    deepseek_base_url: str
    deepseek_chat_model: str
    deepseek_api_key_configured: bool
    embedding_provider: str
    reranker_provider: str
    reranker_model: str
    vector_store: str
    vector_db_dir: str
    vector_collection_name: str
    langsmith_tracing: bool
    langsmith_project: str
    use_llm: bool


class ProjectFilesRequest(BaseModel):
    """Request body for listing project files."""

    project_path: str = Field(..., min_length=1)


class ProjectFileItem(BaseModel):
    """One scanned project file."""

    path: str
    file_type: str


class ProjectFilesResponse(BaseModel):
    """Response body for project file listing."""

    files: list[ProjectFileItem]


class ProjectSummaryRequest(BaseModel):
    """Request body for summarizing project files."""

    project_path: str = Field(..., min_length=1)


class ProjectSummaryResponse(BaseModel):
    """Response body for project file summary."""

    total_files: int
    file_type_counts: dict[str, int]


class ProjectIndexRequest(BaseModel):
    """Request body for preparing project assets for retrieval."""

    project_path: str | None = None
    pdf_path: str | None = None
    persist: bool = False
    collection_name: str | None = None


class ProjectIndexResponse(BaseModel):
    """Response body for the lightweight project index summary."""

    total_files: int
    file_type_counts: dict[str, int]
    paper_chunks: int
    code_chunks: int
    doc_chunks: int
    log_chunks: int
    indexed_sources: list[str]
    persisted_vectors: int = 0
    manifest_path: str | None = None
