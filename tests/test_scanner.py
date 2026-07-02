from pathlib import Path

import pytest

from papercode_agent.ingestion.scanner import ProjectScanner

from papercode_agent.main import scan_project


def test_scan_classifies_supported_files(tmp_path: Path) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    (project / "papers").mkdir()
    (project / "src").mkdir()
    (project / "logs").mkdir()
    (project / "results").mkdir()

    (project / "papers" / "paper.pdf").write_text("fake pdf")
    (project / "README.md").write_text("# Sample")
    (project / "src" / "main.py").write_text("print('hello')")
    (project / "logs" / "run.log").write_text("ok")
    (project / "results" / "metrics.csv").write_text("name,value")
    (project / "notes.txt").write_text("ignored")
    (project / "requirements.txt").write_text("numpy")
    (project / "LICENSE").write_text("MIT")
    (project / "dataset.zip").write_text("fake zip")
    (project / "config.yaml").write_text("seed: 0")

    scanner = ProjectScanner()

    files = scanner.scan(project)

    file_types = {file.path.name: file.file_type for file in files}

    assert file_types == {
        "paper.pdf": "paper",
        "README.md": "doc",
        "main.py": "code",
        "run.log": "log",
        "metrics.csv": "result",
        "notes.txt": "doc",
        "requirements.txt": "config",
        "LICENSE": "doc",
        "dataset.zip": "archive",
        "config.yaml": "config",
    }


def test_scan_ignores_common_generated_dirs(tmp_path: Path) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    ignored_dir = project / "__pycache__"
    ignored_dir.mkdir()
    (ignored_dir / "cached.py").write_text("ignored")

    scanner = ProjectScanner()

    files = scanner.scan(project)

    assert files == []


def test_scan_requires_existing_directory(tmp_path: Path) -> None:
    scanner = ProjectScanner()

    with pytest.raises(FileNotFoundError):
        scanner.scan(tmp_path / "missing")


def test_scan_project_prints_discovered_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "sample_project"
    project.mkdir()

    src_dir = project / "src"
    src_dir.mkdir()

    readme = project / "README.md"
    source = src_dir / "main.py"

    readme.write_text("# Sample")
    source.write_text("print('hello')")

    scan_project(project)

    captured = capsys.readouterr()

    assert "doc" in captured.out
    assert "README.md" in captured.out
    assert "code" in captured.out
    assert "src" in captured.out
    assert "main.py" in captured.out
