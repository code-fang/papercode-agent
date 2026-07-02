from pathlib import Path

import pytest

from papercode_agent.config import Settings
from papercode_agent.indexing import embedding_factory
from papercode_agent.indexing.embedding_factory import build_embedding_model
from papercode_agent.indexing.vector_index import HashingEmbeddingModel


def _settings(provider: str) -> Settings:
    return Settings(
        llm_provider="deepseek",
        deepseek_api_key="",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_chat_model="deepseek-v4-flash",
        embedding_provider=provider,
        reranker_provider="none",
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        vector_store="in_memory",
        vector_db_dir=Path("data/indexes/chroma"),
        vector_collection_name="papercode_documents",
        langsmith_tracing=False,
        langsmith_project="papercode-agent",
        use_llm=False,
    )


class FakeSentenceTransformerEmbeddingModel:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def embed(self, text: str) -> list[float]:
        return [1.0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]


def test_build_embedding_model_defaults_to_hashing() -> None:
    model = build_embedding_model(_settings("local_hashing"))

    assert isinstance(model, HashingEmbeddingModel)


def test_build_embedding_model_can_create_qwen3_local(monkeypatch) -> None:
    embedding_factory.clear_embedding_model_cache()
    monkeypatch.setattr(
        embedding_factory,
        "SentenceTransformerEmbeddingModel",
        FakeSentenceTransformerEmbeddingModel,
    )
    monkeypatch.setenv("PAPERCODE_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")

    model = build_embedding_model(_settings("qwen3_local"))

    assert isinstance(model, FakeSentenceTransformerEmbeddingModel)
    assert model.model_name == "Qwen/Qwen3-Embedding-0.6B"


def test_build_embedding_model_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        build_embedding_model(_settings("unknown"))
