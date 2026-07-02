from pathlib import Path

import pytest

from papercode_agent.ingestion.doc_parser import DocParser


def test_parse_markdown_document(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# Project\n\nRun with python main.py", encoding="utf-8")

    chunks = DocParser().parse(readme)

    assert len(chunks) == 1
    assert chunks[0].file_path == readme
    assert chunks[0].section == "README"
    assert "python main.py" in chunks[0].text


def test_parse_requirements_document(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("numpy\nnetworkx", encoding="utf-8")

    chunks = DocParser().parse(requirements)

    assert len(chunks) == 1
    assert chunks[0].section == "Requirements"
    assert "networkx" in chunks[0].text


def test_parse_empty_document_returns_no_chunks(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("", encoding="utf-8")

    chunks = DocParser().parse(readme)

    assert chunks == []


def test_parse_requires_existing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        DocParser().parse(tmp_path / "missing.md")