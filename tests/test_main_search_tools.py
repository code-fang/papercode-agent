from pathlib import Path

from papercode_agent import main


def test_ask_code_uses_retrieval_tool(monkeypatch, capsys, tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    def fake_code_search_tool(project_path: Path, query: str, top_k: int):
        assert project_path == project
        assert query == "GraphCNN"
        assert top_k == 1

        return [
            {
                "source_type": "code",
                "file_path": str(project / "models" / "graphcnn.py"),
                "symbol_name": "GraphCNN",
                "symbol_type": "class",
                "start_line": 9,
                "end_line": 227,
                "text": "class GraphCNN: pass",
                "score": 1.0,
            }
        ]

    monkeypatch.setattr(main, "code_search_tool", fake_code_search_tool)

    main.ask_code(project, "GraphCNN", top_k=1)

    captured = capsys.readouterr()

    assert "symbol: GraphCNN" in captured.out
    assert "models" in captured.out


def test_ask_paper_uses_retrieval_tool(monkeypatch, capsys, tmp_path: Path) -> None:
    expected_pdf_path = tmp_path / "paper.pdf"

    def fake_paper_search_tool(pdf_path: Path, query: str, top_k: int):
        assert pdf_path == expected_pdf_path
        assert query == "graph pooling"
        assert top_k == 1

        return [
            {
                "source_type": "paper",
                "paper_id": "paper",
                "page": 3,
                "chunk_id": "paper_p3_c1",
                "text": "Graph pooling aggregates node representations.",
                "score": 1.0,
            }
        ]

    monkeypatch.setattr(main, "paper_search_tool", fake_paper_search_tool)

    main.ask_paper(expected_pdf_path, "graph pooling", top_k=1)

    captured = capsys.readouterr()

    assert "page: 3" in captured.out
    assert "Graph pooling" in captured.out
