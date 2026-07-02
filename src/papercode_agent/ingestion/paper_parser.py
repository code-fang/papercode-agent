from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass(frozen=True)
class PaperPage:
    """Text extracted from one PDF page."""

    paper_id: str
    page: int
    text: str


@dataclass(frozen=True)
class PaperChunk:
    """A searchable text chunk extracted from a paper."""

    paper_id: str
    page: int
    chunk_id: str
    text: str


class PaperParser:
    """Parse paper PDF files into page-level text."""

    def parse(self, pdf_path: Path) -> list[PaperPage]:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a PDF file: {pdf_path}")

        paper_id = pdf_path.stem
        pages: list[PaperPage] = []

        with fitz.open(pdf_path) as document:
            for page_index, page in enumerate(document):
                text = page.get_text().strip()
                pages.append(
                    PaperPage(
                        paper_id=paper_id,
                        page=page_index + 1,
                        text=text,
                    )
                )

        return pages

    def parse_chunks(self, pdf_path: Path) -> list[PaperChunk]:
        """Parse a PDF file and split extracted pages into chunks."""
        pages = self.parse(pdf_path)
        return self.chunk_pages(pages)

    def chunk_pages(self, pages: list[PaperPage]) -> list[PaperChunk]:
        """Split page-level paper text into paragraph-level chunks."""
        chunks: list[PaperChunk] = []

        for page in pages:
            paragraphs = self._split_paragraphs(page.text)

            for chunk_index, paragraph in enumerate(paragraphs, start=1):
                chunk_id = f"{page.paper_id}_p{page.page}_c{chunk_index}"
                chunks.append(
                    PaperChunk(
                        paper_id=page.paper_id,
                        page=page.page,
                        chunk_id=chunk_id,
                        text=paragraph,
                    )
                )

        return chunks

    def _split_paragraphs(self, text: str) -> list[str]:
        paragraphs = [
            paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()
        ]

        if paragraphs:
            return paragraphs

        stripped_text = text.strip()
        return [stripped_text] if stripped_text else []
