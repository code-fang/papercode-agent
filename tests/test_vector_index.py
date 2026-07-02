import pytest

from papercode_agent.indexing.vector_index import (
    HashingEmbeddingModel,
    InMemoryVectorIndex,
    VectorDocument,
)


def test_hashing_embedding_model_returns_normalized_vector() -> None:
    model = HashingEmbeddingModel(dimensions=16)

    vector = model.embed("graph pooling graph")

    assert len(vector) == 16
    assert sum(value * value for value in vector) == pytest.approx(1.0)


def test_hashing_embedding_model_splits_code_style_identifiers() -> None:
    model = HashingEmbeddingModel(dimensions=32)

    snake_vector = model.embed("graph_pooling")
    spaced_vector = model.embed("graph pooling")

    assert snake_vector == spaced_vector


def test_vector_index_returns_matching_documents() -> None:
    documents = [
        VectorDocument(
            document_id="doc-1",
            text="graph pooling aggregates node features",
            payload={"source": "paper"},
        ),
        VectorDocument(
            document_id="doc-2",
            text="training loss and accuracy curves",
            payload={"source": "log"},
        ),
    ]

    index = InMemoryVectorIndex(
        documents,
        embedding_model=HashingEmbeddingModel(dimensions=64),
    )

    results = index.search("graph pooling", top_k=1)

    assert len(results) == 1
    assert results[0].document.document_id == "doc-1"
    assert results[0].document.payload == {"source": "paper"}
    assert results[0].score == 1.0


def test_vector_index_returns_empty_list_for_empty_or_unmatched_query() -> None:
    documents = [
        VectorDocument(document_id="doc-1", text="graph pooling", payload=1),
    ]
    index = InMemoryVectorIndex(
        documents,
        embedding_model=HashingEmbeddingModel(dimensions=64),
    )

    assert index.search("") == []
    assert index.search("database compaction") == []


class RecordingEmbeddingModel:
    def __init__(self) -> None:
        self.document_texts: list[str] = []
        self.query_texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.query_texts.append(text)
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_texts.extend(texts)
        return [[1.0, 0.0] for _ in texts]


def test_vector_index_uses_query_and_document_embedding_methods() -> None:
    embedding_model = RecordingEmbeddingModel()
    documents = [
        VectorDocument(document_id="doc-1", text="graph pooling", payload=1),
    ]

    index = InMemoryVectorIndex(
        documents,
        embedding_model=embedding_model,
    )

    results = index.search("where is graph pooling", top_k=1)

    assert results
    assert embedding_model.document_texts == ["graph pooling"]
    assert embedding_model.query_texts == ["where is graph pooling"]
