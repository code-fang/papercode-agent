from pathlib import Path

from fastapi.testclient import TestClient

from papercode_agent.api.app import app


def test_project_files_api_returns_classified_files(tmp_path: Path) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    (project / "README.md").write_text("# Sample", encoding="utf-8")
    (project / "main.py").write_text("print('hello')", encoding="utf-8")
    (project / "requirements.txt").write_text("numpy", encoding="utf-8")

    client = TestClient(app)

    response = client.post(
        "/projects/files",
        json={"project_path": str(project)},
    )

    assert response.status_code == 200

    payload = response.json()
    files = {item["path"]: item["file_type"] for item in payload["files"]}

    assert files == {
        "README.md": "doc",
        "main.py": "code",
        "requirements.txt": "config",
    }