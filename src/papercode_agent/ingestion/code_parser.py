import ast
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CodeChunk:
    """A code chunk extracted from a source file."""

    file_path: Path
    language: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    text: str


class CodeParser:
    """Parse source files into symbol-level code chunks."""

    def parse(self, file_path: Path) -> list[CodeChunk]:
        if not file_path.exists():
            raise FileNotFoundError(f"Code file does not exist: {file_path}")

        if file_path.suffix.lower() != ".py":
            return self._parse_plain_text(file_path)

        return self._parse_python(file_path)

    def _parse_python(self, file_path: Path) -> list[CodeChunk]:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        lines = source.splitlines()

        chunks: list[CodeChunk] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                chunks.append(
                    self._build_chunk(
                        file_path=file_path,
                        language="python",
                        symbol_name=node.name,
                        symbol_type="class",
                        start_line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                        lines=lines,
                    )
                )

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chunks.append(
                    self._build_chunk(
                        file_path=file_path,
                        language="python",
                        symbol_name=node.name,
                        symbol_type="function",
                        start_line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                        lines=lines,
                    )
                )

        chunks.sort(key=lambda chunk: chunk.start_line)
        return chunks

    def _parse_plain_text(self, file_path: Path) -> list[CodeChunk]:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        line_count = len(text.splitlines())

        return [
            CodeChunk(
                file_path=file_path,
                language="text",
                symbol_name=file_path.name,
                symbol_type="file",
                start_line=1,
                end_line=max(line_count, 1),
                text=text,
            )
        ]

    def _build_chunk(
        self,
        file_path: Path,
        language: str,
        symbol_name: str,
        symbol_type: str,
        start_line: int,
        end_line: int,
        lines: list[str],
    ) -> CodeChunk:
        text = "\n".join(lines[start_line - 1 : end_line])

        return CodeChunk(
            file_path=file_path,
            language=language,
            symbol_name=symbol_name,
            symbol_type=symbol_type,
            start_line=start_line,
            end_line=end_line,
            text=text,
        )