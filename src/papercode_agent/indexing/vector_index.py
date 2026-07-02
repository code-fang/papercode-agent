from dataclasses import dataclass
import hashlib
import math
import re
from typing import Generic, Protocol, TypeVar


T = TypeVar("T")


class EmbeddingModel(Protocol):
    """Minimal embedding model interface used by vector search."""

    def embed(self, text: str) -> list[float]:
        """Embed one generic text string."""
        ...

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple generic text strings."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a retrieval query."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed retrieval documents."""
        ...


@dataclass(frozen=True)
class VectorDocument(Generic[T]):
    """A text document plus payload stored in a vector index."""

    document_id: str
    text: str
    payload: T


@dataclass(frozen=True)
class VectorSearchResult(Generic[T]):
    """A normalized vector search result."""

    document: VectorDocument[T]
    score: float


class HashingEmbeddingModel:
    """A deterministic local embedding model for lightweight RAG learning.

    This is not a replacement for production embedding models. It gives the
    project a local vector-search shape without requiring external services.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive.")

        self._dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        """Convert text into a normalized hashing vector."""
        vector = [0.0] * self._dimensions

        for token in self._tokenize(text):
            index = self._stable_index(token)
            vector[index] += 1.0

        return self._normalize(vector)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple text strings."""
        return [self.embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a retrieval query."""
        return self.embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed retrieval documents."""
        return self.embed_many(texts)

    def _stable_index(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], byteorder="big", signed=False)

        return value % self._dimensions

    def _normalize(self, vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(value * value for value in vector))

        if norm == 0:
            return vector

        return [value / norm for value in vector]

    def _tokenize(self, text: str) -> list[str]:
        normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
        normalized = normalized.replace("_", " ")

        return [
            token.lower()
            for token in re.findall(r"[A-Za-z0-9]+", normalized)
            if token
        ]


class SentenceTransformerEmbeddingModel:
    """Local embedding model backed by sentence-transformers.

    Qwen3-Embedding models are instruction-aware. Query embeddings use the
    model's built-in ``query`` prompt, while document embeddings are encoded
    directly.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        query_prompt_name: str = "query",
        tokenizer_padding_side: str = "left",
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is required for qwen3_local embeddings. "
                'Install it with: pip install -e ".[embeddings]"'
            ) from error

        self._model_name = model_name
        self._query_prompt_name = query_prompt_name
        self._model = SentenceTransformer(
            model_name,
            tokenizer_kwargs={"padding_side": tokenizer_padding_side},
        )

    @property
    def model_name(self) -> str:
        """Return the Hugging Face model id."""
        return self._model_name

    def embed(self, text: str) -> list[float]:
        """Embed one generic text string."""
        return self.embed_documents([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple generic text strings."""
        return self.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a retrieval query with the model's query prompt."""
        vectors = self._model.encode([text], prompt_name=self._query_prompt_name)

        return _to_float_vectors(vectors)[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed retrieval documents without query instructions."""
        if not texts:
            return []

        vectors = self._model.encode(texts)

        return _to_float_vectors(vectors)


class InMemoryVectorIndex(Generic[T]):
    """A small cosine-similarity vector index for local retrieval."""

    def __init__(
        self,
        documents: list[VectorDocument[T]],
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self._documents = documents
        self._embedding_model = embedding_model or HashingEmbeddingModel()
        self._document_vectors = self._embedding_model.embed_documents(
            [document.text for document in documents]
        )

    def search(self, query: str, top_k: int = 5) -> list[VectorSearchResult[T]]:
        """Return documents ranked by cosine similarity to the query."""
        if not query.strip() or top_k <= 0:
            return []

        query_vector = self._embedding_model.embed_query(query)
        scored_results: list[tuple[VectorDocument[T], float]] = []

        for document, document_vector in zip(
            self._documents,
            self._document_vectors,
            strict=True,
        ):
            score = self._cosine_similarity(query_vector, document_vector)

            if score > 0:
                scored_results.append((document, score))

        scored_results.sort(key=lambda result: result[1], reverse=True)

        if not scored_results:
            return []

        top_score = scored_results[0][1]

        return [
            VectorSearchResult(document=document, score=score / top_score)
            for document, score in scored_results[:top_k]
        ]

    def _cosine_similarity(self, left: list[float], right: list[float]) -> float:
        return sum(
            left_value * right_value
            for left_value, right_value in zip(left, right, strict=True)
        )


def _to_float_vectors(raw_vectors: object) -> list[list[float]]:
    if hasattr(raw_vectors, "tolist"):
        raw_vectors = raw_vectors.tolist()

    return [[float(value) for value in vector] for vector in raw_vectors]
