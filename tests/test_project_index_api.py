from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from papercode_agent.api.app import app


def test_project_index_api_returns_chunk_summary(tmp_path: Path) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()
    (project / "logs").mkdir()
    (project / "results").mkdir()
    (project / "scripts").mkdir()

    (project / "README.md").write_text("# Sample\nRun experiments.", encoding="utf-8")
    (project / "requirements.txt").write_text("torch", encoding="utf-8")
    (project / "logs" / "train.log").write_text("accuracy=0.9", encoding="utf-8")
    (project / "results" / "metrics.csv").write_text("name,value", encoding="utf-8")
    (project / "scripts" / "run.sh").write_text("python main.py", encoding="utf-8")
    (project / "model.py").write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def forward(self):",
                "        return 1",
            ]
        ),
        encoding="utf-8",
    )

    pdf_path = tmp_path / "paper.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Graph pooling aggregates node features.")
    document.save(pdf_path)
    document.close()

    client = TestClient(app)

    response = client.post(
        "/projects/index",
        json={
            "project_path": str(project),
            "pdf_path": str(pdf_path),
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["total_files"] == 6
    assert payload["file_type_counts"] == {
        "doc": 1,
        "config": 1,
        "log": 1,
        "result": 1,
        "script": 1,
        "code": 1,
    }
    assert payload["paper_chunks"] == 1
    assert payload["code_chunks"] == 2
    assert payload["doc_chunks"] == 2
    assert payload["log_chunks"] == 3
    assert payload["persisted_vectors"] == 0
    assert any(source.endswith("paper.pdf") for source in payload["indexed_sources"])
    assert any(source.endswith("model.py") for source in payload["indexed_sources"])


def test_project_index_api_requires_project_or_pdf_path() -> None:
    client = TestClient(app)

    response = client.post("/projects/index", json={})

    assert response.status_code == 400
    assert response.json()["detail"] == "project_path or pdf_path is required."


def test_project_index_api_can_persist_vectors(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    (project / "README.md").write_text("# Sample", encoding="utf-8")
    (project / "model.py").write_text("class GraphCNN: pass", encoding="utf-8")

    monkeypatch.setenv("PAPERCODE_VECTOR_DB_DIR", str(tmp_path / "chroma"))

    client = TestClient(app)

    response = client.post(
        "/projects/index",
        json={
            "project_path": str(project),
            "persist": True,
            "collection_name": "api_test_project",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["persisted_vectors"] == 2
    assert payload["manifest_path"].endswith("manifest.json")
    assert (tmp_path / "chroma" / "chroma.sqlite3").exists()
