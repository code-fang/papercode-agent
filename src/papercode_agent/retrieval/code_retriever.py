from dataclasses import dataclass

from papercode_agent.indexing.bm25_index import BM25Index, IndexedDocument
from papercode_agent.ingestion.code_parser import CodeChunk


@dataclass(frozen=True)
class CodeSearchResult:
    """A ranked code chunk returned by code retrieval."""

    chunk: CodeChunk
    score: float


class CodeRetriever:
    """Retrieve code chunks with symbol-aware BM25 matching."""

    def __init__(self, chunks: list[CodeChunk]) -> None:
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

    def search(self, query: str, top_k: int = 5) -> list[CodeSearchResult]:
        """Return code chunks ranked by BM25 relevance."""
        matches = self._index.search(query, top_k=top_k)

        return [
            CodeSearchResult(chunk=match.document.payload, score=match.score)
            for match in matches
        ]

    def _document_id(self, chunk: CodeChunk) -> str:
        return f"{chunk.file_path.as_posix()}:{chunk.start_line}-{chunk.end_line}"

    def _index_text(self, chunk: CodeChunk) -> str:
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
