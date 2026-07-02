from dataclasses import dataclass

from papercode_agent.indexing.bm25_index import BM25Index, IndexedDocument
from papercode_agent.ingestion.doc_parser import DocChunk


@dataclass(frozen=True)
class DocSearchResult:
    """A ranked documentation chunk returned by retrieval."""

    chunk: DocChunk
    score: float


class DocRetriever:
    """Retrieve documentation chunks with a section-aware BM25 index."""

    def __init__(self, chunks: list[DocChunk]) -> None:
        self._index = BM25Index(
            [
                IndexedDocument(
                    document_id=chunk.file_path.as_posix(),
                    text=self._index_text(chunk),
                    payload=chunk,
                )
                for chunk in chunks
            ]
        )

    def search(self, query: str, top_k: int = 5) -> list[DocSearchResult]:
        """Return documentation chunks ranked by BM25 relevance."""
        matches = self._index.search(query, top_k=top_k)

        return [
            DocSearchResult(chunk=match.document.payload, score=match.score)
            for match in matches
        ]

    def _index_text(self, chunk: DocChunk) -> str:
        section_text = " ".join([chunk.section] * 3)

        return "\n".join(
            [
                section_text,
                chunk.file_path.as_posix(),
                chunk.text,
            ]
        )
