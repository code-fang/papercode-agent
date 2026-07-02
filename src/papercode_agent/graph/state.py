from typing import Literal, TypedDict

QuestionType = Literal[
    "paper_question",
    "code_question",
    "paper_code_alignment",
    "experiment_question",
    "project_overview",
    "debug_question",
    "system_question",
    "chitchat_question",
    "unknown",
]


class Evidence(TypedDict, total=False):
    """Evidence item used by retrieval, generation, and verification."""

    source_type: str
    source_id: str
    paper_id: str
    title: str
    section: str
    page: int
    chunk_id: str
    file_path: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    line_start: int
    line_end: int
    text: str
    score: float


class AgentState(TypedDict, total=False):
    """State passed between future LangGraph nodes."""

    user_question: str
    question_type: QuestionType
    plan: list[str]
    retrieval_routes: list[str]
    selected_retriever: str
    pdf_path: str
    project_path: str
    top_k: int
    final_answer: str
    verification_result: dict[str, object]
    paper_evidence: list[Evidence]
    code_evidence: list[Evidence]
    doc_evidence: list[Evidence]
    log_evidence: list[Evidence]
    merged_evidence: list[Evidence]
    search_query: str
    retry_count: int
    use_llm: bool
