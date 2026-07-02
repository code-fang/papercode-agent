from __future__ import annotations

import os
from typing import Any

from papercode_agent.config import Settings, load_settings


def invoke_graph(
    graph: Any,
    state: dict[str, object],
    run_name: str,
    metadata: dict[str, object] | None = None,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Invoke a LangGraph graph with optional LangSmith trace metadata."""
    config = build_trace_config(
        run_name=run_name,
        metadata=metadata,
        settings=settings,
    )

    if config is None:
        return graph.invoke(state)

    return graph.invoke(state, config=config)


def build_trace_config(
    run_name: str,
    metadata: dict[str, object] | None = None,
    settings: Settings | None = None,
) -> dict[str, object] | None:
    """Build RunnableConfig for LangSmith tracing when enabled."""
    loaded_settings = settings or load_settings()

    if not _langsmith_enabled(loaded_settings):
        return None

    return {
        "run_name": run_name,
        "tags": ["papercode-agent", "langgraph"],
        "metadata": {
            "app": "papercode-agent",
            "langsmith_project": loaded_settings.langsmith_project,
            **(metadata or {}),
        },
    }


def _langsmith_enabled(settings: Settings) -> bool:
    return settings.langsmith_tracing and bool(os.getenv("LANGSMITH_API_KEY", ""))
