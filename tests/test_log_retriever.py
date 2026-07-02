from pathlib import Path

from papercode_agent.ingestion.log_parser import LogChunk
from papercode_agent.retrieval.log_retriever import LogRetriever


def test_search_returns_matching_log_chunks() -> None:
    chunks = [
        LogChunk(
            file_path=Path("logs/train.log"),
            line_start=1,
            line_end=2,
            text="epoch=1 accuracy=0.8",
        ),
        LogChunk(
            file_path=Path("scripts/run.sh"),
            line_start=1,
            line_end=1,
            text="python main.py --dataset MUTAG",
        ),
    ]

    results = LogRetriever(chunks).search("accuracy", top_k=1)

    assert len(results) == 1
    assert results[0].chunk.file_path == Path("logs/train.log")


def test_search_prioritizes_path_matches() -> None:
    chunks = [
        LogChunk(
            file_path=Path("scripts/run.sh"),
            line_start=1,
            line_end=1,
            text="python main.py",
        )
    ]

    results = LogRetriever(chunks).search("run")

    assert len(results) == 1
    assert results[0].chunk.file_path == Path("scripts/run.sh")


def test_search_returns_empty_list_when_query_has_no_match() -> None:
    chunks = [
        LogChunk(
            file_path=Path("logs/train.log"),
            line_start=1,
            line_end=1,
            text="training finished",
        )
    ]

    results = LogRetriever(chunks).search("database compaction")

    assert results == []
