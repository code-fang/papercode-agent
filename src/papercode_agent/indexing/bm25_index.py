from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Generic, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class IndexedDocument(Generic[T]):
    """A text document plus the original payload stored in an index."""

    document_id: str
    text: str
    payload: T


@dataclass(frozen=True)
class BM25SearchResult(Generic[T]):
    """A normalized BM25 match returned by the index."""

    document: IndexedDocument[T]
    score: float


class BM25Index(Generic[T]):
    """A small in-memory BM25 index for local RAG retrieval."""

    def __init__(
        self,
        documents: list[IndexedDocument[T]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._documents = documents
        self._k1 = k1
        self._b = b
        self._tokenized_documents = [
            self._tokenize(document.text) for document in documents
        ]
        self._term_frequencies = [
            Counter(tokens) for tokens in self._tokenized_documents
        ]
        self._document_frequencies = self._build_document_frequencies()
        self._average_document_length = self._compute_average_document_length()

    def search(self, query: str, top_k: int = 5) -> list[BM25SearchResult[T]]:
        """Return documents ranked by BM25 score, normalized to 0..1."""
        query_terms = self._tokenize(query)

        if not query_terms or top_k <= 0:
            return []

        scored_results: list[tuple[IndexedDocument[T], float]] = []

        for document, term_frequencies, document_tokens in zip(
            self._documents,
            self._term_frequencies,
            self._tokenized_documents,
            strict=True,
        ):
            raw_score = self._score_document(
                query_terms=query_terms,
                term_frequencies=term_frequencies,
                document_length=len(document_tokens),
            )

            if raw_score > 0:
                scored_results.append((document, raw_score))

        scored_results.sort(key=lambda result: result[1], reverse=True)

        if not scored_results:
            return []

        top_score = scored_results[0][1]

        return [
            BM25SearchResult(document=document, score=score / top_score)
            for document, score in scored_results[:top_k]
        ]

    def _score_document(
        self,
        query_terms: list[str],
        term_frequencies: Counter[str],
        document_length: int,
    ) -> float:
        score = 0.0

        for term in query_terms:
            term_frequency = term_frequencies.get(term, 0)

            if term_frequency == 0:
                continue

            idf = self._inverse_document_frequency(term)
            denominator = term_frequency + self._k1 * (
                1
                - self._b
                + self._b * document_length / self._average_document_length
            )
            score += idf * (term_frequency * (self._k1 + 1)) / denominator

        return score

    def _inverse_document_frequency(self, term: str) -> float:
        document_count = len(self._documents)
        document_frequency = self._document_frequencies.get(term, 0)

        return math.log(1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5))

    def _build_document_frequencies(self) -> Counter[str]:
        document_frequencies: Counter[str] = Counter()

        for tokens in self._tokenized_documents:
            document_frequencies.update(set(tokens))

        return document_frequencies

    def _compute_average_document_length(self) -> float:
        if not self._tokenized_documents:
            return 1.0

        total_length = sum(len(tokens) for tokens in self._tokenized_documents)
        average_length = total_length / len(self._tokenized_documents)

        return average_length or 1.0

    def _tokenize(self, text: str) -> list[str]:
        normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
        normalized = normalized.replace("_", " ")

        return [
            token.lower()
            for token in re.findall(r"[A-Za-z0-9]+", normalized)
            if token
        ]
