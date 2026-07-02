from dataclasses import dataclass, field
from pathlib import Path

from papercode_agent.indexing.bm25_index import BM25Index, IndexedDocument
from papercode_agent.indexing.vector_index import (
    EmbeddingModel,
    HashingEmbeddingModel,
    InMemoryVectorIndex,
    VectorDocument,
)
from papercode_agent.ingestion.code_parser import CodeChunk
from papercode_agent.ingestion.doc_parser import DocChunk
from papercode_agent.ingestion.log_parser import LogChunk
from papercode_agent.ingestion.paper_parser import PaperChunk

MetadataValue = str | int | float


@dataclass(frozen=True)
class RetrievalDocument:
    """A normalized document that can be searched across source types."""

    source_type: str
    source_id: str
    text: str
    metadata: dict[str, MetadataValue] = field(default_factory=dict)
    search_text: str | None = None


@dataclass(frozen=True)
class HybridSearchResult:
    """A normalized retrieval result returned by a hybrid retriever."""

    document: RetrievalDocument
    score: float
    retriever_name: str

    def to_evidence(self) -> dict[str, object]:
        """Convert a retrieval result into graph evidence format."""
        return {
            "source_type": self.document.source_type,
            "source_id": self.document.source_id,
            **self.document.metadata,
            "text": self.document.text,
            "score": self.score,
        }


class HybridRetriever:
    """Search multiple source types through a unified retrieval interface.

    The current implementation combines BM25 and local vector search. The
    interface is intentionally shaped so symbol search or reranking can be added
    later.
    """

    def __init__(
        self,
        documents: list[RetrievalDocument],
        bm25_weight: float = 0.6,
        vector_weight: float = 0.4,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self._documents = documents
        self._bm25_weight = bm25_weight
        self._vector_weight = vector_weight
        self._embedding_model = embedding_model or HashingEmbeddingModel()

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_types: list[str] | None = None,
    ) -> list[HybridSearchResult]:
        """Search all selected source types and return globally ranked results."""
        documents = self._filter_documents(source_types)

        if not documents:
            return []

        bm25_matches = self._build_bm25_index(documents).search(
            query,
            top_k=top_k,
        )
        vector_matches = self._build_vector_index(documents).search(
            query,
            top_k=top_k,
        )

        scores: dict[str, float] = {}
        documents_by_id = {document.source_id: document for document in documents}

        for match in bm25_matches:
            source_id = match.document.payload.source_id
            scores[source_id] = scores.get(source_id, 0.0) + (
                self._bm25_weight * match.score
            )

        for match in vector_matches:
            source_id = match.document.payload.source_id
            scores[source_id] = scores.get(source_id, 0.0) + (
                self._vector_weight * match.score
            )

        return self._rank_fused_results(scores, documents_by_id, top_k)

    def search_by_source(
        self,
        query: str,
        top_k_per_source: int = 3,
        source_types: list[str] | None = None,
    ) -> list[HybridSearchResult]:
        """Search each source type separately and merge the results."""
        selected_source_types = source_types or sorted(
            {document.source_type for document in self._documents}
        )

        results: list[HybridSearchResult] = []

        for source_type in selected_source_types:
            results.extend(
                self.search(
                    query=query,
                    top_k=top_k_per_source,
                    source_types=[source_type],
                )
            )

        results.sort(key=lambda result: result.score, reverse=True)
        return results

    def _filter_documents(
        self,
        source_types: list[str] | None,
    ) -> list[RetrievalDocument]:
        if source_types is None:
            return self._documents

        allowed_source_types = set(source_types)
        return [
            document
            for document in self._documents
            if document.source_type in allowed_source_types
        ]

    def _build_bm25_index(
        self,
        documents: list[RetrievalDocument],
    ) -> BM25Index[RetrievalDocument]:
        return BM25Index(
            [
                IndexedDocument(
                    document_id=document.source_id,
                    text=document.search_text or document.text,
                    payload=document,
                )
                for document in documents
            ]
        )

    def _build_vector_index(
        self,
        documents: list[RetrievalDocument],
    ) -> InMemoryVectorIndex[RetrievalDocument]:
        return InMemoryVectorIndex(
            [
                VectorDocument(
                    document_id=document.source_id,
                    text=document.search_text or document.text,
                    payload=document,
                )
                for document in documents
            ],
            embedding_model=self._embedding_model,
        )

    def _rank_fused_results(
        self,
        scores: dict[str, float],
        documents_by_id: dict[str, RetrievalDocument],
        top_k: int,
    ) -> list[HybridSearchResult]:
        scored_source_ids = [
            (source_id, score) for source_id, score in scores.items() if score > 0
        ]
        scored_source_ids.sort(key=lambda result: result[1], reverse=True)

        if not scored_source_ids:
            return []

        top_score = scored_source_ids[0][1]

        return [
            HybridSearchResult(
                document=documents_by_id[source_id],
                score=score / top_score,
                retriever_name="bm25+vector",
            )
            for source_id, score in scored_source_ids[:top_k]
        ]


def paper_chunks_to_documents(chunks: list[PaperChunk]) -> list[RetrievalDocument]:
    """Convert paper chunks into normalized retrieval documents."""
    return [
        RetrievalDocument(
            source_type="paper",
            source_id=chunk.chunk_id,
            text=chunk.text,
            metadata={
                "paper_id": chunk.paper_id,
                "page": chunk.page,
                "chunk_id": chunk.chunk_id,
            },
        )
        for chunk in chunks
    ]


def code_chunks_to_documents(chunks: list[CodeChunk]) -> list[RetrievalDocument]:
    """Convert code chunks into normalized retrieval documents."""
    return [
        RetrievalDocument(
            source_type="code",
            source_id=_code_source_id(chunk),
            text=chunk.text,
            metadata={
                "file_path": chunk.file_path.as_posix(),
                "language": chunk.language,
                "symbol_name": chunk.symbol_name,
                "symbol_type": chunk.symbol_type,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
            },
            search_text=_code_search_text(chunk),
        )
        for chunk in chunks
    ]


def doc_chunks_to_documents(chunks: list[DocChunk]) -> list[RetrievalDocument]:
    """Convert documentation chunks into normalized retrieval documents."""
    return [
        RetrievalDocument(
            source_type="doc",
            source_id=f"{chunk.file_path.as_posix()}:{chunk.section}",
            text=chunk.text,
            metadata={
                "file_path": chunk.file_path.as_posix(),
                "section": chunk.section,
            },
            search_text="\n".join([chunk.section, chunk.file_path.as_posix(), chunk.text]),
        )
        for chunk in chunks
    ]


def log_chunks_to_documents(chunks: list[LogChunk]) -> list[RetrievalDocument]:
    """Convert log, script, and result chunks into retrieval documents."""
    return [
        RetrievalDocument(
            source_type="log",
            source_id=_line_source_id(chunk.file_path, chunk.line_start, chunk.line_end),
            text=chunk.text,
            metadata={
                "file_path": chunk.file_path.as_posix(),
                "line_start": chunk.line_start,
                "line_end": chunk.line_end,
            },
            search_text="\n".join(
                [
                    chunk.file_path.as_posix(),
                    chunk.file_path.name,
                    chunk.text,
                ]
            ),
        )
        for chunk in chunks
    ]


def _code_source_id(chunk: CodeChunk) -> str:
    return _line_source_id(chunk.file_path, chunk.start_line, chunk.end_line)


def _line_source_id(file_path: Path, line_start: int, line_end: int) -> str:
    return f"{file_path.as_posix()}:{line_start}-{line_end}"


def _code_search_text(chunk: CodeChunk) -> str:
    symbol_text = " ".join([chunk.symbol_name.replace("_", " ")] * 3)
    path_text = chunk.file_path.as_posix().replace("/", " ")

    return "\n".join(
        [
            symbol_text,
            chunk.symbol_name,
            chunk.symbol_type,
            path_text,
            chunk.text,
        ]
    )
