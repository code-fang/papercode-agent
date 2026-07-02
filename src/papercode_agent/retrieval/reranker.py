from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from papercode_agent.config import Settings, load_settings
from papercode_agent.graph.state import Evidence


class Reranker(Protocol):
    """Minimal interface for reranking retrieved evidence."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return one relevance score for each text."""
        ...


class Qwen3Reranker:
    """Local Qwen3 reranker backed by sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = "Qwen/Qwen3-Reranker-0.6B") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is required for qwen3_local reranking. "
                'Install it with: pip install -e ".[embeddings]"'
            ) from error

        self._model_name = model_name
        self._model = CrossEncoder(model_name)

    @property
    def model_name(self) -> str:
        """Return the Hugging Face model id."""
        return self._model_name

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Score query/document pairs."""
        if not texts:
            return []

        raw_scores = self._model.predict([(query, text) for text in texts])

        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()

        return [float(score) for score in raw_scores]


def rerank_evidence(
    query: str,
    evidence: list[Evidence],
    top_k_per_source: int,
    settings: Settings | None = None,
) -> list[Evidence]:
    """Rerank evidence within each source type when configured."""
    loaded_settings = settings or load_settings()

    if loaded_settings.reranker_provider.strip().lower() in {"", "none", "disabled"}:
        return evidence

    reranker = build_reranker(loaded_settings)
    groups: dict[str, list[Evidence]] = {}

    for item in evidence:
        source_type = str(item.get("source_type", ""))
        groups.setdefault(source_type, []).append(item)

    reranked: list[Evidence] = []

    for source_items in groups.values():
        reranked.extend(_rerank_group(query, source_items, top_k_per_source, reranker))

    reranked.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)

    return reranked


def build_reranker(settings: Settings | None = None) -> Reranker:
    """Build the configured reranker."""
    loaded_settings = settings or load_settings()
    provider = loaded_settings.reranker_provider.strip().lower()

    if provider in {"qwen3_local", "qwen3", "qwen"}:
        return _build_qwen3_reranker(loaded_settings.reranker_model)

    raise ValueError(f"Unsupported reranker provider: {provider}")


def clear_reranker_cache() -> None:
    """Clear cached local reranker models."""
    _build_qwen3_reranker.cache_clear()


@lru_cache(maxsize=2)
def _build_qwen3_reranker(model_name: str) -> Qwen3Reranker:
    return Qwen3Reranker(model_name=model_name)


def _rerank_group(
    query: str,
    evidence: list[Evidence],
    top_k: int,
    reranker: Reranker,
) -> list[Evidence]:
    if not evidence:
        return []

    texts = [str(item.get("text", "")) for item in evidence]
    rerank_scores = reranker.score(query, texts)
    scored_items = [
        (
            item,
            _normalize_score(score),
        )
        for item, score in zip(evidence, rerank_scores, strict=True)
    ]
    scored_items.sort(key=lambda item: item[1], reverse=True)

    return [
        {
            **item,
            "score": score,
            "rerank_score": score,
        }
        for item, score in scored_items[:top_k]
    ]


def _normalize_score(score: float) -> float:
    # Cross-encoder scores are not guaranteed to be in 0..1. This monotonic
    # transform keeps ordering while making downstream display predictable.
    if score >= 0:
        return 1.0 / (1.0 + 2.718281828 ** (-score))

    return 1.0 - (1.0 / (1.0 + 2.718281828 ** score))
