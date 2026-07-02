from pathlib import Path

import pytest

from papercode_agent.ingestion.code_parser import CodeParser


def test_parse_python_extracts_classes_and_functions(tmp_path: Path) -> None:
    source = tmp_path / "sample.py"
    source.write_text(
        "\n".join(
            [
                "class Model:",
                "    def forward(self):",
                "        return 1",
                "",
                "def train():",
                "    return 2",
            ]
        ),
        encoding="utf-8",
    )

    parser = CodeParser()

    chunks = parser.parse(source)

    symbols = {(chunk.symbol_name, chunk.symbol_type) for chunk in chunks}

    assert symbols == {
        ("Model", "class"),
        ("forward", "function"),
        ("train", "function"),
    }

    model_chunk = chunks[0]
    assert model_chunk.symbol_name == "Model"
    assert model_chunk.start_line == 1
    assert model_chunk.end_line == 3
    assert "class Model" in model_chunk.text


def test_parse_requires_existing_file(tmp_path: Path) -> None:
    parser = CodeParser()

    with pytest.raises(FileNotFoundError):
        parser.parse(tmp_path / "missing.py")


def test_parse_non_python_file_as_plain_text(tmp_path: Path) -> None:
    source = tmp_path / "sample.cpp"
    source.write_text("int main() { return 0; }", encoding="utf-8")

    parser = CodeParser()

    chunks = parser.parse(source)

    assert len(chunks) == 1
    assert chunks[0].symbol_name == "sample.cpp"
    assert chunks[0].symbol_type == "file"
    assert chunks[0].language == "text"