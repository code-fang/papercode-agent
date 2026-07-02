from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocChunk:
    """A text chunk extracted from project documentation."""

    file_path: Path
    section: str
    text: str


class DocParser:
    """Parse project documentation files into searchable chunks."""

    def parse(self, file_path: Path) -> list[DocChunk]:
        if not file_path.exists():
            raise FileNotFoundError(f"Document file does not exist: {file_path}")

        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()

        if not text:
            return []

        return [
            DocChunk(
                file_path=file_path,
                section=self._infer_section(file_path),
                text=text,
            )
        ]

    def _infer_section(self, file_path: Path) -> str:
        name = file_path.name.lower()

        if name == "readme.md":
            return "README"

        if name == "requirements.txt":
            return "Requirements"

        if name.startswith("license"):
            return "License"

        return file_path.stem