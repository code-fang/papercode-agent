from dataclasses import dataclass

from papercode_agent.indexing.bm25_index import BM25Index, IndexedDocument
from papercode_agent.ingestion.log_parser import LogChunk


@dataclass(frozen=True)
class LogSearchResult:
    """A ranked log/script/result chunk returned by retrieval."""

    chunk: LogChunk
    score: float


class LogRetriever:
    """Retrieve log, script, and result chunks with path-aware BM25 matching."""

    def __init__(self, chunks: list[LogChunk]) -> None:
        self._index = BM25Index(
            [
                IndexedDocument(
                    document_id=self._document_id(chunk),
                    text=self._index_text(chunk),
                    payload=chunk,
                )
                for chunk in chunks
            ]
        )

    def search(self, query: str, top_k: int = 5) -> list[LogSearchResult]:
        """Return log chunks ranked by BM25 relevance."""
        matches = self._index.search(query, top_k=top_k)

        return [
            LogSearchResult(chunk=match.document.payload, score=match.score)
            for match in matches
        ]

    def _document_id(self, chunk: LogChunk) -> str:
        return f"{chunk.file_path.as_posix()}:{chunk.line_start}-{chunk.line_end}"

    def _index_text(self, chunk: LogChunk) -> str:
        path_text = " ".join([chunk.file_path.as_posix().replace("/", " ")] * 3)

        return "\n".join(
            [
                path_text,
                chunk.text,
            ]
        )
