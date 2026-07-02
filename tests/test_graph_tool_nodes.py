from pathlib import Path

from papercode_agent.graph.nodes import retrieve_code, retrieve_mixed


def test_retrieve_code_calls_code_search_tool(monkeypatch, tmp_path: Path) -> None:
    calls = {}

    def fake_code_search_tool(project_path: Path, query: str, top_k: int):
        calls["project_path"] = project_path
        calls["query"] = query
        calls["top_k"] = top_k
        return [
            {
                "source_type": "code",
                "source_id": "model.py:1-3",
                "file_path": "model.py",
                "symbol_name": "GraphCNN",
                "symbol_type": "class",
                "start_line": 1,
                "end_line": 3,
                "text": "class GraphCNN: pass",
                "score": 1.0,
            }
        ]

    monkeypatch.setattr(
        "papercode_agent.graph.nodes.code_search_tool",
        fake_code_search_tool,
    )

    state = retrieve_code(
        {
            "project_path": str(tmp_path),
            "user_question": "GraphCNN",
            "top_k": 2,
        }
    )

    assert calls["project_path"] == tmp_path
    assert calls["query"] == "GraphCNN"
    assert calls["top_k"] == 2
    assert state["selected_retriever"] == "code"
    assert state["code_evidence"][0]["symbol_name"] == "GraphCNN"


def test_retrieve_mixed_calls_hybrid_search_tool(monkeypatch, tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    project_path = tmp_path / "project"

    calls = {}

    def fake_hybrid_search_tool(
        query: str,
        project_path: Path | None = None,
        pdf_path: Path | None = None,
        top_k: int = 3,
        source_types: list[str] | None = None,
    ):
        calls["query"] = query
        calls["project_path"] = project_path
        calls["pdf_path"] = pdf_path
        calls["top_k"] = top_k
        calls["source_types"] = source_types
        return [
            {
                "source_type": "paper",
                "source_id": "paper_p1_c1",
                "paper_id": "paper",
                "page": 1,
                "chunk_id": "paper_p1_c1",
                "text": "paper evidence",
                "score": 1.0,
            },
            {
                "source_type": "code",
                "source_id": "model.py:1-3",
                "file_path": "model.py",
                "symbol_name": "GraphCNN",
                "symbol_type": "class",
                "start_line": 1,
                "end_line": 3,
                "text": "code evidence",
                "score": 0.9,
            },
        ]

    monkeypatch.setattr(
        "papercode_agent.graph.nodes.hybrid_search_tool",
        fake_hybrid_search_tool,
    )

    state = retrieve_mixed(
        {
            "project_path": str(project_path),
            "pdf_path": str(pdf_path),
            "user_question": "graph pooling",
            "top_k": 1,
        }
    )

    assert calls["query"] == "graph pooling"
    assert calls["project_path"] == project_path
    assert calls["pdf_path"] == pdf_path
    assert calls["top_k"] == 1
    assert calls["source_types"] == ["paper", "code", "doc", "log"]

    assert state["selected_retriever"] == "mixed"
    assert state["paper_evidence"]
    assert state["code_evidence"]
    assert state["doc_evidence"] == []
    assert state["log_evidence"] == []