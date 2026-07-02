from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from papercode_agent.indexing.vector_index import VectorDocument, VectorSearchResult


T = TypeVar("T")
MetadataValue = str | int | float | bool
Metadata = dict[str, MetadataValue]


@dataclass(frozen=True)
class ChromaStoredDocument(Generic[T]):
    """A vector document plus metadata stored in Chroma."""

    document: VectorDocument[T]
    metadata: Metadata


class ChromaVectorIndex(Generic[T]):
    """Persistent vector index backed by local ChromaDB."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "papercode_documents",
    ) -> None:
        try:
            import chromadb
        except ImportError as error:
            raise RuntimeError(
                "chromadb is required for persistent vector storage. "
                'Install it with: pip install -e ".[vectorstore]"'
            ) from error

        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(collection_name)

    def upsert(
        self,
        documents: list[ChromaStoredDocument[T]],
        embeddings: list[list[float]],
    ) -> None:
        """Insert or update documents and their embeddings."""
        if len(documents) != len(embeddings):
            raise ValueError("documents and embeddings must have the same length.")

        if not documents:
            return

        self._collection.upsert(
            ids=[item.document.document_id for item in documents],
            documents=[item.document.text for item in documents],
            embeddings=embeddings,
            metadatas=[dict(item.metadata) for item in documents],
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        source_type: str | None = None,
    ) -> list[VectorSearchResult[Metadata]]:
        """Search persisted vectors by query embedding."""
        if top_k <= 0 or self.count() == 0:
            return []

        query_args: dict[str, object] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }

        if source_type:
            query_args["where"] = {"source_type": source_type}

        result = self._collection.query(**query_args)

        ids = result.get("ids", [[]])[0]
        texts = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        if not ids:
            return []

        scores = [_distance_to_score(distance) for distance in distances]
        top_score = max(scores) if scores else 0.0

        return [
            VectorSearchResult(
                document=VectorDocument(
                    document_id=str(document_id),
                    text=str(text),
                    payload=dict(metadata or {}),
                ),
                score=(score / top_score) if top_score > 0 else 0.0,
            )
            for document_id, text, metadata, score in zip(
                ids,
                texts,
                metadatas,
                scores,
                strict=True,
            )
        ]

    def count(self) -> int:
        """Return the number of vectors in the collection."""
        return int(self._collection.count())

    def documents(self, source_type: str | None = None) -> list[VectorDocument[Metadata]]:
        """Return persisted documents, optionally filtered by source type."""
        if self.count() == 0:
            return []

        get_args: dict[str, object] = {
            "include": ["documents", "metadatas"],
        }

        if source_type:
            get_args["where"] = {"source_type": source_type}

        result = self._collection.get(**get_args)
        ids = result.get("ids", [])
        texts = result.get("documents", [])
        metadatas = result.get("metadatas", [])

        return [
            VectorDocument(
                document_id=str(document_id),
                text=str(text),
                payload=dict(metadata or {}),
            )
            for document_id, text, metadata in zip(
                ids,
                texts,
                metadatas,
                strict=True,
            )
        ]


def _distance_to_score(distance: float) -> float:
    return 1.0 / (1.0 + float(distance))
