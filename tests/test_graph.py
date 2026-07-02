from papercode_agent.graph.builder import (
    build_planning_graph,
    build_routed_planning_graph,
    build_retrieval_graph,
    build_answer_graph,
    build_refining_answer_graph,
)
from pathlib import Path

import fitz


def test_planning_graph_runs_classify_plan_and_route() -> None:
    graph = build_planning_graph()

    state = graph.invoke({"user_question": "论文中的 graph pooling 在代码哪里实现？"})

    assert state.get("question_type") == "paper_code_alignment"
    assert state.get("plan") is not None
    assert state.get("retrieval_routes") == ["paper", "code", "doc"]


def test_routed_graph_routes_paper_question_to_paper_retriever() -> None:
    graph = build_routed_planning_graph()

    state = graph.invoke({"user_question": "这篇 paper 的 method 是什么？"})

    assert state.get("question_type") == "paper_question"
    assert state.get("selected_retriever") == "paper"
    assert state.get("paper_evidence") is not None
    assert state.get("code_evidence") is None


def test_routed_graph_routes_code_question_to_code_retriever() -> None:
    graph = build_routed_planning_graph()

    state = graph.invoke({"user_question": "GraphCNN class 在哪里？"})

    assert state.get("question_type") == "code_question"
    assert state.get("selected_retriever") == "code"
    assert state.get("code_evidence") is not None
    assert state.get("paper_evidence") is None


def test_routed_graph_routes_alignment_question_to_mixed_retriever() -> None:
    graph = build_routed_planning_graph()

    state = graph.invoke({"user_question": "论文中的 graph pooling 在代码哪里实现？"})

    assert state.get("question_type") == "paper_code_alignment"
    assert state.get("selected_retriever") == "mixed"
    assert state.get("paper_evidence") is not None
    assert state.get("code_evidence") is not None


def test_routed_graph_routes_unknown_question_to_no_retrieval() -> None:
    graph = build_routed_planning_graph()

    state = graph.invoke({"user_question": "随便说点什么"})

    assert state.get("question_type") == "unknown"
    assert state.get("selected_retriever") == "none"
    assert state.get("paper_evidence") == []
    assert state.get("code_evidence") == []


def test_retrieval_graph_retrieves_paper_evidence(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Graph pooling aggregates node representations.")
    document.save(pdf_path)
    document.close()

    graph = build_retrieval_graph()

    state = graph.invoke(
        {
            "user_question": "paper method graph pooling",
            "pdf_path": str(pdf_path),
            "top_k": 1,
        }
    )

    assert state.get("selected_retriever") == "paper"
    paper_evidence = state.get("paper_evidence")
    assert paper_evidence is not None
    assert len(paper_evidence) == 1
    assert paper_evidence[0]["page"] == 1


def test_retrieval_graph_retrieves_code_evidence(tmp_path: Path) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    source = project / "model.py"
    source.write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def forward(self):",
                "        return 'graph pooling'",
            ]
        ),
        encoding="utf-8",
    )

    graph = build_retrieval_graph()

    state = graph.invoke(
        {
            "user_question": "GraphCNN class",
            "project_path": str(project),
            "top_k": 1,
        }
    )

    assert state.get("selected_retriever") == "code"
    code_evidence = state.get("code_evidence")
    assert code_evidence is not None
    assert len(code_evidence) == 1
    assert code_evidence[0]["symbol_name"] == "GraphCNN"


def test_retrieval_graph_retrieves_mixed_evidence(tmp_path: Path) -> None:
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

    readme = project / "README.md"
    readme.write_text(
        "Graph pooling is configured in the model implementation.",
        encoding="utf-8",
    )
    scripts_dir = project / "scripts"
    scripts_dir.mkdir()
    run_script = scripts_dir / "run.sh"
    run_script.write_text("graph pooling experiment", encoding="utf-8")

    graph = build_retrieval_graph()

    state = graph.invoke(
        {
            "user_question": "论文中的 graph pooling 在代码哪里实现？",
            "pdf_path": str(pdf_path),
            "project_path": str(project),
            "top_k": 1,
        }
    )

    assert state.get("selected_retriever") == "mixed"
    assert state.get("paper_evidence")
    assert state.get("code_evidence")

    doc_evidence = state.get("doc_evidence")
    assert doc_evidence is not None
    assert len(doc_evidence) == 1
    assert doc_evidence[0]["source_type"] == "doc"

    log_evidence = state.get("log_evidence")
    assert log_evidence is not None
    assert len(log_evidence) == 1
    assert log_evidence[0]["source_type"] == "log"


def test_answer_graph_generates_and_verifies_alignment_answer(tmp_path: Path) -> None:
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

    graph = build_answer_graph()

    state = graph.invoke(
        {
            "user_question": "论文中的 graph pooling 在代码哪里实现？",
            "pdf_path": str(pdf_path),
            "project_path": str(project),
            "top_k": 1,
        }
    )

    assert state.get("selected_retriever") == "mixed"
    assert state.get("final_answer")
    assert "page=1" in state.get("final_answer", "")

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["is_supported"] is True
    assert verification["need_more_evidence"] is False

    merged_evidence = state.get("merged_evidence")
    assert merged_evidence is not None
    assert len(merged_evidence) >= 2


def test_answer_graph_reports_missing_evidence_for_unknown_question() -> None:
    graph = build_answer_graph()

    state = graph.invoke({"user_question": "随便说点什么"})

    assert state.get("selected_retriever") == "none"
    assert state.get("final_answer")

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["is_supported"] is False
    assert verification["need_more_evidence"] is True
    assert state.get("merged_evidence") == []


def test_answer_graph_handles_system_question_without_retrieval() -> None:
    graph = build_answer_graph()

    state = graph.invoke({"user_question": "你是谁？"})

    assert state.get("question_type") == "system_question"
    assert state.get("selected_retriever") == "none"
    assert "PaperCode Agent" in state.get("final_answer", "")

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["is_supported"] is True
    assert verification["need_more_evidence"] is False


def test_refining_answer_graph_stops_after_two_retries_when_evidence_missing() -> None:
    graph = build_refining_answer_graph()

    state = graph.invoke({"user_question": "随便说点什么"})

    assert state.get("selected_retriever") == "none"
    assert state.get("retry_count") == 2

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["need_more_evidence"] is True


def test_answer_graph_verifies_paper_question_with_only_paper_evidence(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "sample.pdf"

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "This paper presents a method for graph pooling.")
    document.save(pdf_path)
    document.close()

    graph = build_refining_answer_graph()

    state = graph.invoke(
        {
            "user_question": "What is the paper method?",
            "pdf_path": str(pdf_path),
            "top_k": 1,
        }
    )

    assert state.get("question_type") == "paper_question"
    assert state.get("selected_retriever") == "paper"
    assert state.get("paper_evidence")
    assert not state.get("code_evidence")

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["is_supported"] is True
    assert verification["missing_evidence"] == []
    assert verification["need_more_evidence"] is False


def test_answer_graph_verifies_code_question_with_only_code_evidence(
    tmp_path: Path,
) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    source = project / "model.py"
    source.write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def forward(self):",
                "        return 1",
            ]
        ),
        encoding="utf-8",
    )

    graph = build_refining_answer_graph()

    state = graph.invoke(
        {
            "user_question": "GraphCNN class",
            "project_path": str(project),
            "top_k": 1,
        }
    )

    assert state.get("question_type") == "code_question"
    assert state.get("selected_retriever") == "code"
    assert state.get("code_evidence")
    assert not state.get("paper_evidence")

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["is_supported"] is True
    assert verification["missing_evidence"] == []
    assert verification["need_more_evidence"] is False


def test_answer_graph_verifies_project_overview_with_doc_evidence(
    tmp_path: Path,
) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    readme = project / "README.md"
    readme.write_text(
        "Project overview: run experiments with python main.py",
        encoding="utf-8",
    )

    graph = build_refining_answer_graph()

    state = graph.invoke(
        {
            "user_question": "project overview",
            "project_path": str(project),
            "top_k": 1,
        }
    )

    assert state.get("question_type") == "project_overview"
    assert state.get("doc_evidence")

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["is_supported"] is True
    assert verification["missing_evidence"] == []


def test_answer_graph_verifies_experiment_question_with_log_evidence(
    tmp_path: Path,
) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    scripts_dir = project / "scripts"
    scripts_dir.mkdir()
    run_script = scripts_dir / "run.sh"
    run_script.write_text(
        "dataset result accuracy command",
        encoding="utf-8",
    )

    graph = build_refining_answer_graph()

    state = graph.invoke(
        {
            "user_question": "dataset result accuracy",
            "project_path": str(project),
            "top_k": 1,
        }
    )

    assert state.get("question_type") == "experiment_question"
    assert state.get("log_evidence")

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["is_supported"] is True
    assert verification["missing_evidence"] == []


def test_answer_graph_verifies_debug_question_with_log_evidence(
    tmp_path: Path,
) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    logs_dir = project / "logs"
    logs_dir.mkdir()
    log_file = logs_dir / "run.log"
    log_file.write_text(
        "RuntimeError error failed dataset load",
        encoding="utf-8",
    )

    graph = build_refining_answer_graph()

    state = graph.invoke(
        {
            "user_question": "RuntimeError error failed",
            "project_path": str(project),
            "top_k": 1,
        }
    )

    assert state.get("question_type") == "debug_question"
    assert state.get("log_evidence")

    verification = state.get("verification_result")
    assert verification is not None
    assert verification["is_supported"] is True
    assert verification["missing_evidence"] == []
