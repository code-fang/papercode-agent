from papercode_agent.ingestion.paper_parser import PaperChunk
from papercode_agent.retrieval.paper_retriever import PaperRetriever


def test_search_returns_matching_chunks_ranked_by_score() -> None:
    chunks = [
        PaperChunk(
            paper_id="sample",
            page=1,
            chunk_id="sample_p1_c1",
            text="This paper proposes a storage engine for compaction.",
        ),
        PaperChunk(
            paper_id="sample",
            page=2,
            chunk_id="sample_p2_c1",
            text="The evaluation compares throughput and latency.",
        ),
    ]

    retriever = PaperRetriever(chunks)

    results = retriever.search("storage compaction", top_k=1)

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "sample_p1_c1"
    assert results[0].score == 1.0


def test_search_returns_empty_list_when_query_has_no_match() -> None:
    chunks = [
        PaperChunk(
            paper_id="sample",
            page=1,
            chunk_id="sample_p1_c1",
            text="This paper discusses storage systems.",
        )
    ]

    retriever = PaperRetriever(chunks)

    results = retriever.search("neural network")

    assert results == []


def test_search_respects_top_k() -> None:
    chunks = [
        PaperChunk(
            paper_id="sample",
            page=1,
            chunk_id="sample_p1_c1",
            text="storage compaction",
        ),
        PaperChunk(
            paper_id="sample",
            page=2,
            chunk_id="sample_p2_c1",
            text="storage latency",
        ),
    ]

    retriever = PaperRetriever(chunks)

    results = retriever.search("storage", top_k=1)

    assert len(results) == 1