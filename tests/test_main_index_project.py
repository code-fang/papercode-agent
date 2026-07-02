from pathlib import Path

from papercode_agent.main import index_project


def test_index_project_prints_summary(capsys, tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "README.md").write_text("# Sample", encoding="utf-8")
    (project / "model.py").write_text("class GraphCNN: pass", encoding="utf-8")

    index_project(project_path=project)

    captured = capsys.readouterr()

    assert "total_files: 2" in captured.out
    assert "code_chunks: 1" in captured.out
    assert "doc_chunks: 1" in captured.out
    assert "persisted_vectors: 0" in captured.out


def test_index_project_can_persist_vectors(capsys, tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "README.md").write_text("# Sample", encoding="utf-8")
    (project / "model.py").write_text("class GraphCNN: pass", encoding="utf-8")

    monkeypatch.setenv("PAPERCODE_VECTOR_DB_DIR", str(tmp_path / "chroma"))

    index_project(
        project_path=project,
        persist=True,
        collection_name="cli_test_project",
    )

    captured = capsys.readouterr()

    assert "persisted_vectors: 2" in captured.out
    assert (tmp_path / "chroma" / "chroma.sqlite3").exists()
