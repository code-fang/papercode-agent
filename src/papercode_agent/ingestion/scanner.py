from dataclasses import dataclass
from pathlib import Path

IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "target",
    "node_modules",
}


@dataclass(frozen=True)
class ProjectFile:
    """A file discovered inside a research project."""

    path: Path
    file_type: str


class ProjectScanner:
    """Scan a project directory and classify supported files."""

    def scan(self, project_root: Path) -> list[ProjectFile]:
        if not project_root.exists():
            raise FileNotFoundError(f"Project path does not exist: {project_root}")
        if not project_root.is_dir():
            raise NotADirectoryError(f"Project path is not a directory: {project_root}")

        files: list[ProjectFile] = []
        for path in project_root.rglob("*"):
            if self._should_ignore(path):
                continue

            if path.is_file():
                file_type = self._classify_file(path)
                if file_type is not None:
                    files.append(ProjectFile(path=path, file_type=file_type))

        return files

    def _should_ignore(self, path: Path) -> bool:
        return any(part in IGNORED_DIRS for part in path.parts)

    def _classify_file(self, path: Path) -> str | None:
        name = path.name.lower()
        suffix = path.suffix.lower()

        if name in {"license", "license.txt"}:
            return "doc"

        if name in {"requirements.txt"}:
            return "config"

        if suffix == ".pdf":
            return "paper"

        if suffix in {".md", ".txt"}:
            return "doc"

        if suffix in {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}:
            return "config"

        if suffix in {".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".java", ".go", ".rs"}:
            return "code"

        if suffix == ".sh":
            return "script"

        if suffix == ".log":
            return "log"

        if suffix == ".csv":
            return "result"

        if suffix in {".zip", ".tar", ".gz", ".tgz"}:
            return "archive"

        return None
