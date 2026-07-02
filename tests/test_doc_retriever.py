from pathlib import Path

from papercode_agent.ingestion.doc_parser import DocChunk
from papercode_agent.retrieval.doc_retriever import DocRetriever


def test_search_returns_matching_document_chunks() -> None:
    chunks = [
        DocChunk(
            file_path=Path("README.md"),
            section="README",
            text="Run experiments with python main.py",
        ),
        DocChunk(
            file_path=Path("LICENSE"),
            section="License",
            text="MIT License",
        ),
    ]

    results = DocRetriever(chunks).search("run experiments", top_k=1)

    assert len(results) == 1
    assert results[0].chunk.file_path == Path("README.md")
    assert results[0].score == 1.0


def test_search_prioritizes_section_matches() -> None:
    chunks = [
        DocChunk(
            file_path=Path("requirements.txt"),
            section="Requirements",
            text="numpy networkx",
        )
    ]

    results = DocRetriever(chunks).search("requirements")

    assert len(results) == 1
    assert results[0].chunk.section == "Requirements"


def test_search_returns_empty_list_when_query_has_no_match() -> None:
    chunks = [
        DocChunk(
            file_path=Path("README.md"),
            section="README",
            text="installation guide",
        )
    ]

    results = DocRetriever(chunks).search("graph pooling")

    assert results == []