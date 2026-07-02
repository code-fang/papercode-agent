from dataclasses import dataclass

from papercode_agent.indexing.bm25_index import BM25Index, IndexedDocument
from papercode_agent.ingestion.paper_parser import PaperChunk


@dataclass(frozen=True)
class PaperSearchResult:
    """A ranked paper chunk returned by paper retrieval."""

    chunk: PaperChunk
    score: float


class PaperRetriever:
    """Retrieve paper chunks with a local BM25 index."""

    def __init__(self, chunks: list[PaperChunk]) -> None:
        self._index = BM25Index(
            [
                IndexedDocument(
                    document_id=chunk.chunk_id,
                    text=chunk.text,
                    payload=chunk,
                )
                for chunk in chunks
            ]
        )

    def search(self, query: str, top_k: int = 5) -> list[PaperSearchResult]:
        """Return paper chunks ranked by BM25 relevance."""
        matches = self._index.search(query, top_k=top_k)

        return [
            PaperSearchResult(chunk=match.document.payload, score=match.score)
            for match in matches
        ]
