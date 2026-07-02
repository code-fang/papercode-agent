from pathlib import Path

from papercode_agent.ingestion.code_parser import CodeChunk
from papercode_agent.retrieval.code_retriever import CodeRetriever


def test_search_prioritizes_symbol_matches() -> None:
    chunks = [
        CodeChunk(
            file_path=Path("models/graphcnn.py"),
            language="python",
            symbol_name="next_layer_eps",
            symbol_type="function",
            start_line=147,
            end_line=168,
            text="pooled = pooled + (1 + self.eps[layer]) * h",
        ),
        CodeChunk(
            file_path=Path("models/graphcnn.py"),
            language="python",
            symbol_name="forward",
            symbol_type="function",
            start_line=195,
            end_line=227,
            text="for layer in range(self.num_layers - 1): pass",
        ),
    ]

    retriever = CodeRetriever(chunks)

    results = retriever.search("next layer eps", top_k=1)

    assert len(results) == 1
    assert results[0].chunk.symbol_name == "next_layer_eps"


def test_search_returns_text_matches() -> None:
    chunks = [
        CodeChunk(
            file_path=Path("models/graphcnn.py"),
            language="python",
            symbol_name="forward",
            symbol_type="function",
            start_line=195,
            end_line=227,
            text="graph pooling uses torch sparse matrix multiplication",
        )
    ]

    retriever = CodeRetriever(chunks)

    results = retriever.search("graph pooling")

    assert len(results) == 1
    assert results[0].chunk.symbol_name == "forward"


def test_search_returns_empty_list_when_query_has_no_match() -> None:
    chunks = [
        CodeChunk(
            file_path=Path("models/graphcnn.py"),
            language="python",
            symbol_name="forward",
            symbol_type="function",
            start_line=195,
            end_line=227,
            text="compute model output",
        )
    ]

    retriever = CodeRetriever(chunks)

    results = retriever.search("database compaction")

    assert results == []