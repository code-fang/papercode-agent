from papercode_agent.indexing.chroma_index import (
    ChromaStoredDocument,
    ChromaVectorIndex,
)
from papercode_agent.indexing.vector_index import VectorDocument


def test_chroma_vector_index_persists_and_searches_documents(tmp_path) -> None:
    persist_dir = tmp_path / "chroma"
    index = ChromaVectorIndex(
        persist_dir=persist_dir,
        collection_name="test_collection",
    )

    index.upsert(
        documents=[
            ChromaStoredDocument(
                document=VectorDocument(
                    document_id="doc-1",
                    text="Graph pooling is implemented in graphcnn.py.",
                    payload={"source_type": "code"},
                ),
                metadata={"source_type": "code", "file_path": "models/graphcnn.py"},
            ),
            ChromaStoredDocument(
                document=VectorDocument(
                    document_id="doc-2",
                    text="Installation instructions are in README.",
                    payload={"source_type": "doc"},
                ),
                metadata={"source_type": "doc", "file_path": "README.md"},
            ),
        ],
        embeddings=[
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )

    reopened_index = ChromaVectorIndex(
        persist_dir=persist_dir,
        collection_name="test_collection",
    )
    results = reopened_index.search([1.0, 0.0], top_k=1)

    assert reopened_index.count() == 2
    assert len(results) == 1
    assert results[0].document.document_id == "doc-1"
    assert results[0].document.payload["source_type"] == "code"
    assert results[0].document.payload["file_path"] == "models/graphcnn.py"


def test_chroma_vector_index_filters_by_source_type(tmp_path) -> None:
    persist_dir = tmp_path / "chroma"
    index = ChromaVectorIndex(
        persist_dir=persist_dir,
        collection_name="test_collection",
    )

    index.upsert(
        documents=[
            ChromaStoredDocument(
                document=VectorDocument(
                    document_id="code-1",
                    text="GraphCNN class implementation.",
                    payload={},
                ),
                metadata={"source_type": "code", "source_id": "code-1"},
            ),
            ChromaStoredDocument(
                document=VectorDocument(
                    document_id="doc-1",
                    text="GraphCNN usage documentation.",
                    payload={},
                ),
                metadata={"source_type": "doc", "source_id": "doc-1"},
            ),
        ],
        embeddings=[
            [1.0, 0.0],
            [1.0, 0.0],
        ],
    )

    results = index.search([1.0, 0.0], top_k=2, source_type="doc")

    assert len(results) == 1
    assert results[0].document.document_id == "doc-1"
    assert results[0].document.payload["source_type"] == "doc"


def test_chroma_vector_index_lists_persisted_documents(tmp_path) -> None:
    persist_dir = tmp_path / "chroma"
    index = ChromaVectorIndex(
        persist_dir=persist_dir,
        collection_name="test_collection",
    )

    index.upsert(
        documents=[
            ChromaStoredDocument(
                document=VectorDocument(
                    document_id="code-1",
                    text="GraphCNN class implementation.",
                    payload={},
                ),
                metadata={"source_type": "code", "source_id": "code-1"},
            ),
            ChromaStoredDocument(
                document=VectorDocument(
                    document_id="doc-1",
                    text="GraphCNN usage documentation.",
                    payload={},
                ),
                metadata={"source_type": "doc", "source_id": "doc-1"},
            ),
        ],
        embeddings=[
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )

    documents = index.documents(source_type="code")

    assert len(documents) == 1
    assert documents[0].document_id == "code-1"
    assert documents[0].payload["source_type"] == "code"
