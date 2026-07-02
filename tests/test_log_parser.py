from pathlib import Path

import pytest

from papercode_agent.ingestion.log_parser import LogParser


def test_parse_log_file(tmp_path: Path) -> None:
    log_file = tmp_path / "run.log"
    log_file.write_text(
        "epoch=1 accuracy=0.8\n"
        "epoch=2 accuracy=0.9",
        encoding="utf-8",
    )

    chunks = LogParser().parse(log_file)

    assert len(chunks) == 1
    assert chunks[0].file_path == log_file
    assert chunks[0].line_start == 1
    assert chunks[0].line_end == 2
    assert "accuracy=0.9" in chunks[0].text


def test_parse_script_file(tmp_path: Path) -> None:
    script_file = tmp_path / "run.sh"
    script_file.write_text(
        "python main.py --dataset MUTAG",
        encoding="utf-8",
    )

    chunks = LogParser().parse(script_file)

    assert len(chunks) == 1
    assert "python main.py" in chunks[0].text


def test_parse_empty_file_returns_no_chunks(tmp_path: Path) -> None:
    log_file = tmp_path / "empty.log"
    log_file.write_text("", encoding="utf-8")

    chunks = LogParser().parse(log_file)

    assert chunks == []


def test_parse_requires_existing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        LogParser().parse(tmp_path / "missing.log")