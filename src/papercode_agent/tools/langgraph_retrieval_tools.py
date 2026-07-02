import json
from pathlib import Path

from langchain_core.tools import tool

from papercode_agent.tools.retrieval_tools import (
    code_search_tool,
    doc_search_tool,
    hybrid_search_tool,
    log_search_tool,
    paper_search_tool,
)


@tool
def paper_search_langgraph_tool(
    query: str,
    pdf_path: str = "",
    top_k: int = 3,
) -> str:
    """Search paper PDF evidence and return JSON evidence."""
    if not pdf_path:
        return json.dumps({"error": "pdf_path is required"}, ensure_ascii=False)

    evidence = paper_search_tool(
        pdf_path=Path(pdf_path),
        query=query,
        top_k=top_k,
    )

    return json.dumps(evidence, ensure_ascii=False)


@tool
def code_search_langgraph_tool(
    query: str,
    project_path: str = "",
    top_k: int = 3,
) -> str:
    """Search source code evidence and return JSON evidence."""
    if not project_path:
        return json.dumps({"error": "project_path is required"}, ensure_ascii=False)

    evidence = code_search_tool(
        project_path=Path(project_path),
        query=query,
        top_k=top_k,
    )

    return json.dumps(evidence, ensure_ascii=False)


@tool
def doc_search_langgraph_tool(
    query: str,
    project_path: str = "",
    top_k: int = 3,
) -> str:
    """Search project documentation evidence and return JSON evidence."""
    if not project_path:
        return json.dumps({"error": "project_path is required"}, ensure_ascii=False)

    evidence = doc_search_tool(
        project_path=Path(project_path),
        query=query,
        top_k=top_k,
    )

    return json.dumps(evidence, ensure_ascii=False)


@tool
def log_search_langgraph_tool(
    query: str,
    project_path: str = "",
    top_k: int = 3,
) -> str:
    """Search logs, scripts, and result files and return JSON evidence."""
    if not project_path:
        return json.dumps({"error": "project_path is required"}, ensure_ascii=False)

    evidence = log_search_tool(
        project_path=Path(project_path),
        query=query,
        top_k=top_k,
    )

    return json.dumps(evidence, ensure_ascii=False)


@tool
def hybrid_search_langgraph_tool(
    query: str,
    project_path: str = "",
    pdf_path: str = "",
    top_k: int = 3,
) -> str:
    """Search paper, code, docs, logs with hybrid retrieval and return JSON evidence."""
    evidence = hybrid_search_tool(
        query=query,
        project_path=Path(project_path) if project_path else None,
        pdf_path=Path(pdf_path) if pdf_path else None,
        top_k=top_k,
        source_types=["paper", "code", "doc", "log"],
    )

    return json.dumps(evidence, ensure_ascii=False)
