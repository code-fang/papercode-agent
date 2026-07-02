from pathlib import Path

from papercode_agent.ingestion.project_loader import (
    build_persistent_project_index,
    parse_project_code,
    parse_project_docs,
    parse_project_logs,
)
from papercode_agent.indexing.manifest import read_project_manifest


def test_parse_project_code_parses_supported_code_files(tmp_path: Path) -> None:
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

    readme = project / "README.md"
    readme.write_text("# Sample", encoding="utf-8")

    chunks = parse_project_code(project)

    symbols = {chunk.symbol_name for chunk in chunks}

    assert "GraphCNN" in symbols
    assert "forward" in symbols


def test_parse_project_docs_parses_doc_and_config_files(tmp_path: Path) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    readme = project / "README.md"
    readme.write_text("# Sample\nRun with python main.py", encoding="utf-8")

    requirements = project / "requirements.txt"
    requirements.write_text("numpy\nnetworkx", encoding="utf-8")

    source = project / "model.py"
    source.write_text("class GraphCNN: pass", encoding="utf-8")

    chunks = parse_project_docs(project)

    sections = {chunk.section for chunk in chunks}
    texts = "\n".join(chunk.text for chunk in chunks)

    assert "README" in sections
    assert "Requirements" in sections
    assert "networkx" in texts
    assert "class GraphCNN" not in texts


def test_parse_project_logs_parses_logs_scripts_and_results(tmp_path: Path) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    logs_dir = project / "logs"
    logs_dir.mkdir()
    scripts_dir = project / "scripts"
    scripts_dir.mkdir()
    results_dir = project / "results"
    results_dir.mkdir()

    (logs_dir / "train.log").write_text("accuracy=0.9", encoding="utf-8")
    (scripts_dir / "run.sh").write_text("python main.py", encoding="utf-8")
    (results_dir / "metrics.csv").write_text("name,value", encoding="utf-8")
    (project / "README.md").write_text("# Sample", encoding="utf-8")
    (project / "model.py").write_text("class GraphCNN: pass", encoding="utf-8")

    chunks = parse_project_logs(project)

    file_names = {chunk.file_path.name for chunk in chunks}
    texts = "\n".join(chunk.text for chunk in chunks)

    assert file_names == {"train.log", "run.sh", "metrics.csv"}
    assert "accuracy=0.9" in texts
    assert "# Sample" not in texts
    assert "class GraphCNN" not in texts


def test_build_persistent_project_index_writes_chroma_vectors(
    tmp_path: Path,
) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    (project / "README.md").write_text("# Sample\nRun experiments.", encoding="utf-8")
    (project / "model.py").write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def forward(self):",
                "        return 'graph pooling'",
            ]
        ),
        encoding="utf-8",
    )

    persist_dir = tmp_path / "chroma"

    summary = build_persistent_project_index(
        project_path=project,
        persist_dir=persist_dir,
        collection_name="test_project",
    )

    assert summary.code_chunks == 2
    assert summary.doc_chunks == 1
    assert summary.persisted_vectors == 3
    assert (persist_dir / "chroma.sqlite3").exists()
    assert summary.manifest_path is not None

    manifest = read_project_manifest(Path(summary.manifest_path))

    assert manifest["collection_name"] == "test_project"
    assert manifest["vector_store"] == "chroma"
    assert manifest["code_chunks"] == 2
    assert manifest["doc_chunks"] == 1
    assert manifest["persisted_vectors"] == 3
