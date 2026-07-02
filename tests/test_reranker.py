from pathlib import Path

import pytest

from papercode_agent.config import Settings
from papercode_agent.graph.state import Evidence
from papercode_agent.retrieval import reranker
from papercode_agent.retrieval.reranker import build_reranker, rerank_evidence


def _settings(provider: str) -> Settings:
    return Settings(
        llm_provider="deepseek",
        deepseek_api_key="",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_chat_model="deepseek-v4-flash",
        embedding_provider="local_hashing",
        reranker_provider=provider,
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        vector_store="in_memory",
        vector_db_dir=Path("data/indexes/chroma"),
        vector_collection_name="papercode_documents",
        langsmith_tracing=False,
        langsmith_project="papercode-agent",
        use_llm=False,
    )


class FakeReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        return [10.0 if "GraphCNN" in text else -10.0 for text in texts]


class FakeQwen3Reranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [1.0 for _ in texts]


def test_rerank_evidence_is_noop_when_disabled() -> None:
    evidence = [_evidence("doc", "README", 1.0)]

    assert rerank_evidence("GraphCNN", evidence, 1, settings=_settings("none")) == evidence


def test_rerank_evidence_reranks_within_source_type(monkeypatch) -> None:
    monkeypatch.setattr(reranker, "build_reranker", lambda settings: FakeReranker())
    evidence = [
        _evidence("code", "optimizer training loop", 1.0),
        _evidence("code", "class GraphCNN: pass", 0.2),
        _evidence("doc", "GraphCNN usage documentation", 0.1),
    ]

    results = rerank_evidence(
        query="GraphCNN",
        evidence=evidence,
        top_k_per_source=1,
        settings=_settings("qwen3_local"),
    )

    assert len(results) == 2
    assert results[0]["text"] == "class GraphCNN: pass"
    assert results[0]["rerank_score"] > 0.99
    assert results[1]["source_type"] == "doc"


def test_build_reranker_can_create_qwen3_local(monkeypatch) -> None:
    reranker.clear_reranker_cache()
    monkeypatch.setattr(reranker, "Qwen3Reranker", FakeQwen3Reranker)

    model = build_reranker(_settings("qwen3_local"))

    assert isinstance(model, FakeQwen3Reranker)
    assert model.model_name == "Qwen/Qwen3-Reranker-0.6B"


def test_build_reranker_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported reranker provider"):
        build_reranker(_settings("unknown"))


def _evidence(source_type: str, text: str, score: float) -> Evidence:
    return {
        "source_type": source_type,
        "source_id": text,
        "text": text,
        "score": score,
    }
