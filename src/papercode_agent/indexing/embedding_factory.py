from functools import lru_cache
import os

from papercode_agent.config import Settings, load_settings
from papercode_agent.indexing.vector_index import (
    EmbeddingModel,
    HashingEmbeddingModel,
    SentenceTransformerEmbeddingModel,
)


DEFAULT_QWEN3_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def build_embedding_model(settings: Settings | None = None) -> EmbeddingModel:
    """Build the configured embedding model.

    Supported providers:

    - ``local_hashing``: deterministic lightweight embedding for tests/learning
    - ``qwen3_local``: local Qwen3-Embedding through sentence-transformers
    """
    loaded_settings = settings or load_settings()
    provider = loaded_settings.embedding_provider.strip().lower()

    if provider in {"local_hashing", "hashing"}:
        return HashingEmbeddingModel()

    if provider in {"qwen3_local", "qwen3", "qwen"}:
        model_name = os.getenv(
            "PAPERCODE_EMBEDDING_MODEL",
            DEFAULT_QWEN3_EMBEDDING_MODEL,
        )
        return _build_sentence_transformer_model(model_name=model_name)

    raise ValueError(f"Unsupported embedding provider: {provider}")


def clear_embedding_model_cache() -> None:
    """Clear cached local embedding models.

    This is mainly useful in tests or when changing model-related environment
    variables inside the same Python process.
    """
    _build_sentence_transformer_model.cache_clear()


@lru_cache(maxsize=2)
def _build_sentence_transformer_model(model_name: str) -> SentenceTransformerEmbeddingModel:
    return SentenceTransformerEmbeddingModel(model_name=model_name)
