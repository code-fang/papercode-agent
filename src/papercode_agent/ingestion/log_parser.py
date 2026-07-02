from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LogChunk:
    """A text chunk extracted from logs, scripts, or result files."""

    file_path: Path
    line_start: int
    line_end: int
    text: str


class LogParser:
    """Parse logs, scripts, and result files into text chunks."""

    def parse(self, file_path: Path) -> list[LogChunk]:
        if not file_path.exists():
            raise FileNotFoundError(f"Log file does not exist: {file_path}")

        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()

        if not text:
            return []

        lines = text.splitlines()

        return [
            LogChunk(
                file_path=file_path,
                line_start=1,
                line_end=len(lines),
                text=text,
            )
        ]