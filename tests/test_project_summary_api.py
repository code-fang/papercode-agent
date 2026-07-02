from pathlib import Path

from fastapi.testclient import TestClient

from papercode_agent.api.app import app


def test_project_summary_api_returns_file_type_counts(tmp_path: Path) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    (project / "README.md").write_text("# Sample", encoding="utf-8")
    (project / "main.py").write_text("print('hello')", encoding="utf-8")
    (project / "util.py").write_text("def helper(): pass", encoding="utf-8")
    (project / "requirements.txt").write_text("numpy", encoding="utf-8")
    (project / "dataset.zip").write_text("fake zip", encoding="utf-8")

    client = TestClient(app)

    response = client.post(
        "/projects/summary",
        json={"project_path": str(project)},
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["total_files"] == 5
    assert payload["file_type_counts"] == {
        "doc": 1,
        "code": 2,
        "config": 1,
        "archive": 1,
    }