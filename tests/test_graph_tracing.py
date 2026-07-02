from pathlib import Path

from papercode_agent.config import Settings
from papercode_agent.graph.tracing import build_trace_config, invoke_graph


class FakeGraph:
    def __init__(self) -> None:
        self.config = None

    def invoke(self, state, config=None):
        self.config = config
        return {"state": state, "config": config}


def _settings(langsmith_tracing: bool) -> Settings:
    return Settings(
        llm_provider="deepseek",
        deepseek_api_key="",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_chat_model="deepseek-v4-flash",
        embedding_provider="local_hashing",
        reranker_provider="none",
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        vector_store="in_memory",
        vector_db_dir=Path("data/indexes/chroma"),
        vector_collection_name="papercode_documents",
        langsmith_tracing=langsmith_tracing,
        langsmith_project="paper-demo",
        use_llm=False,
    )


def test_build_trace_config_returns_none_when_langsmith_disabled(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    config = build_trace_config(
        run_name="papercode.graph_chat",
        settings=_settings(langsmith_tracing=True),
    )

    assert config is None


def test_invoke_graph_passes_langsmith_config_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    graph = FakeGraph()

    state = invoke_graph(
        graph=graph,
        state={"user_question": "GraphCNN"},
        run_name="papercode.graph_chat",
        metadata={"entrypoint": "test"},
        settings=_settings(langsmith_tracing=True),
    )

    assert graph.config is not None
    assert graph.config["run_name"] == "papercode.graph_chat"
    assert graph.config["metadata"]["entrypoint"] == "test"
    assert graph.config["metadata"]["langsmith_project"] == "paper-demo"
    assert "langgraph" in graph.config["tags"]
    assert state["config"] == graph.config
