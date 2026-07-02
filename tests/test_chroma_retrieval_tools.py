from pathlib import Path

from papercode_agent.indexing.chroma_index import (
    ChromaStoredDocument,
    ChromaVectorIndex,
)
from papercode_agent.indexing.vector_index import HashingEmbeddingModel, VectorDocument
from papercode_agent.tools.retrieval_tools import code_search_tool, hybrid_search_tool


def test_code_search_tool_reads_from_persistent_chroma(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _prepare_chroma_environment(tmp_path, monkeypatch)
    _seed_retrieval_collection(tmp_path)

    results = code_search_tool(
        project_path=tmp_path / "does-not-exist",
        query="GraphCNN",
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["source_type"] == "code"
    assert results[0]["file_path"] == "models/graphcnn.py"
    assert "GraphCNN" in results[0]["text"]


def test_persistent_chroma_search_fuses_bm25_with_vector_results(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _prepare_chroma_environment(tmp_path, monkeypatch)
    embedding_model = HashingEmbeddingModel()
    query_embedding = embedding_model.embed_query("GraphCNN")
    documents = [
        ChromaStoredDocument(
            document=VectorDocument(
                document_id="models/graphcnn.py:1-10",
                text="class GraphCNN: pass",
                payload={},
            ),
            metadata={
                "source_type": "code",
                "source_id": "models/graphcnn.py:1-10",
                "file_path": "models/graphcnn.py",
                "symbol_name": "GraphCNN",
                "symbol_type": "class",
                "start_line": 1,
                "end_line": 10,
            },
        ),
        ChromaStoredDocument(
            document=VectorDocument(
                document_id="models/noise.py:1-10",
                text="optimizer scheduler training loop",
                payload={},
            ),
            metadata={
                "source_type": "code",
                "source_id": "models/noise.py:1-10",
                "file_path": "models/noise.py",
                "symbol_name": "Noise",
                "symbol_type": "class",
                "start_line": 1,
                "end_line": 10,
            },
        ),
    ]
    index = ChromaVectorIndex(
        persist_dir=tmp_path / "chroma",
        collection_name="retrieval_test",
    )
    index.upsert(
        documents=documents,
        embeddings=[
            [0.0 for _ in query_embedding],
            query_embedding,
        ],
    )

    results = code_search_tool(
        project_path=tmp_path / "does-not-exist",
        query="GraphCNN",
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["file_path"] == "models/graphcnn.py"


def test_hybrid_search_tool_reads_filtered_sources_from_persistent_chroma(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _prepare_chroma_environment(tmp_path, monkeypatch)
    _seed_retrieval_collection(tmp_path)

    results = hybrid_search_tool(
        query="GraphCNN",
        top_k=1,
        source_types=["doc"],
    )

    assert len(results) == 1
    assert results[0]["source_type"] == "doc"
    assert results[0]["file_path"] == "README.md"


def _prepare_chroma_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PAPERCODE_VECTOR_STORE", "chroma")
    monkeypatch.setenv("PAPERCODE_VECTOR_DB_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("PAPERCODE_VECTOR_COLLECTION_NAME", "retrieval_test")
    monkeypatch.setenv("PAPERCODE_EMBEDDING_PROVIDER", "local_hashing")


def _seed_retrieval_collection(tmp_path: Path) -> None:
    embedding_model = HashingEmbeddingModel()
    documents = [
        ChromaStoredDocument(
            document=VectorDocument(
                document_id="models/graphcnn.py:1-10",
                text="class GraphCNN: pass",
                payload={},
            ),
            metadata={
                "source_type": "code",
                "source_id": "models/graphcnn.py:1-10",
                "file_path": "models/graphcnn.py",
                "symbol_name": "GraphCNN",
                "symbol_type": "class",
                "start_line": 1,
                "end_line": 10,
            },
        ),
        ChromaStoredDocument(
            document=VectorDocument(
                document_id="README.md:README",
                text="GraphCNN usage documentation.",
                payload={},
            ),
            metadata={
                "source_type": "doc",
                "source_id": "README.md:README",
                "file_path": "README.md",
                "section": "README",
            },
        ),
    ]

    index = ChromaVectorIndex(
        persist_dir=tmp_path / "chroma",
        collection_name="retrieval_test",
    )
    index.upsert(
        documents=documents,
        embeddings=embedding_model.embed_documents(
            [document.document.text for document in documents]
        ),
    )
