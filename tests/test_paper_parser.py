from pathlib import Path

import fitz
import pytest

from papercode_agent.ingestion.paper_parser import PaperParser, PaperPage


def test_parse_pdf_extracts_page_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "This is a sample paper.")
    document.save(pdf_path)
    document.close()

    parser = PaperParser()

    pages = parser.parse(pdf_path)

    assert len(pages) == 1
    assert pages[0].paper_id == "sample"
    assert pages[0].page == 1
    assert "sample paper" in pages[0].text


def test_parse_requires_existing_pdf(tmp_path: Path) -> None:
    parser = PaperParser()

    with pytest.raises(FileNotFoundError):
        parser.parse(tmp_path / "missing.pdf")


def test_parse_requires_pdf_extension(tmp_path: Path) -> None:
    text_file = tmp_path / "paper.txt"
    text_file.write_text("not a pdf")

    parser = PaperParser()

    with pytest.raises(ValueError):
        parser.parse(text_file)


def test_chunk_pages_splits_page_text_into_chunks() -> None:
    pages = [
        PaperPage(
            paper_id="sample",
            page=1,
            text="First paragraph.\n\nSecond paragraph.",
        )
    ]

    parser = PaperParser()

    chunks = parser.chunk_pages(pages)

    assert len(chunks) == 2
    assert chunks[0].paper_id == "sample"
    assert chunks[0].page == 1
    assert chunks[0].chunk_id == "sample_p1_c1"
    assert chunks[0].text == "First paragraph."
    assert chunks[1].chunk_id == "sample_p1_c2"
    assert chunks[1].text == "Second paragraph."
