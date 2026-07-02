from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from papercode_agent.api.app import app


def test_chat_api_returns_graph_answer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "The paper discusses graph pooling.")
    document.save(pdf_path)
    document.close()

    project = tmp_path / "sample_project"
    project.mkdir()
    source = project / "model.py"
    source.write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def graph_pooling(self):",
                "        return 1",
            ]
        ),
        encoding="utf-8",
    )

    client = TestClient(app)

    response = client.post(
        "/chat",
        json={
            "question": "论文中的 graph pooling 在代码哪里实现？",
            "pdf_path": str(pdf_path),
            "project_path": str(project),
            "top_k": 1,
            "use_llm": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()

    assert payload["question_type"] == "paper_code_alignment"
    assert payload["answer"]
    assert payload["verification"]["is_supported"] is True
    assert len(payload["evidence"]) >= 2
    assert payload["use_llm"] is False


def test_chat_api_validates_empty_question() -> None:
    client = TestClient(app)

    response = client.post("/chat", json={"question": ""})

    assert response.status_code == 422
