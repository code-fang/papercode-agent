from pathlib import Path

from papercode_agent.ingestion.code_parser import CodeChunk
from papercode_agent.ingestion.doc_parser import DocChunk
from papercode_agent.ingestion.log_parser import LogChunk
from papercode_agent.ingestion.paper_parser import PaperChunk
from papercode_agent.retrieval.hybrid_retriever import (
    HybridRetriever,
    code_chunks_to_documents,
    doc_chunks_to_documents,
    log_chunks_to_documents,
    paper_chunks_to_documents,
)


def test_hybrid_retriever_searches_multiple_source_types() -> None:
    documents = []
    documents.extend(
        paper_chunks_to_documents(
            [
                PaperChunk(
                    paper_id="paper",
                    page=3,
                    chunk_id="paper_p3_c1",
                    text="Graph pooling aggregates node representations.",
                )
            ]
        )
    )
    documents.extend(
        code_chunks_to_documents(
            [
                CodeChunk(
                    file_path=Path("models/graphcnn.py"),
                    language="python",
                    symbol_name="graph_pooling",
                    symbol_type="function",
                    start_line=10,
                    end_line=12,
                    text="def graph_pooling(self): return graph_features",
                )
            ]
        )
    )
    documents.extend(
        doc_chunks_to_documents(
            [
                DocChunk(
                    file_path=Path("README.md"),
                    section="Usage",
                    text="Run graph pooling experiments.",
                )
            ]
        )
    )
    documents.extend(
        log_chunks_to_documents(
            [
                LogChunk(
                    file_path=Path("logs/train.log"),
                    line_start=1,
                    line_end=1,
                    text="graph pooling accuracy=0.9",
                )
            ]
        )
    )

    results = HybridRetriever(documents).search_by_source(
        query="graph pooling",
        top_k_per_source=1,
        source_types=["paper", "code", "doc", "log"],
    )

    source_types = {result.document.source_type for result in results}

    assert source_types == {"paper", "code", "doc", "log"}


def test_hybrid_retriever_combines_bm25_and_vector_results() -> None:
    documents = paper_chunks_to_documents(
        [
            PaperChunk(
                paper_id="paper",
                page=1,
                chunk_id="paper_p1_c1",
                text="Graph pooling aggregates node features.",
            ),
            PaperChunk(
                paper_id="paper",
                page=2,
                chunk_id="paper_p2_c1",
                text="Training accuracy and loss curves.",
            ),
        ]
    )

    results = HybridRetriever(documents).search("graph pooling", top_k=1)

    assert len(results) == 1
    assert results[0].document.source_id == "paper_p1_c1"
    assert results[0].retriever_name == "bm25+vector"
    assert results[0].score == 1.0


def test_hybrid_result_converts_to_evidence() -> None:
    documents = code_chunks_to_documents(
        [
            CodeChunk(
                file_path=Path("models/graphcnn.py"),
                language="python",
                symbol_name="GraphCNN",
                symbol_type="class",
                start_line=1,
                end_line=5,
                text="class GraphCNN: pass",
            )
        ]
    )

    result = HybridRetriever(documents).search("GraphCNN", top_k=1)[0]
    evidence = result.to_evidence()

    assert evidence["source_type"] == "code"
    assert evidence["file_path"] == "models/graphcnn.py"
    assert evidence["symbol_name"] == "GraphCNN"
    assert evidence["start_line"] == 1
    assert evidence["text"] == "class GraphCNN: pass"
