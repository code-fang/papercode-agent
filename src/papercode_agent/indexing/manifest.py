from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from papercode_agent.config import Settings


def project_manifest_path(vector_db_dir: Path, collection_name: str) -> Path:
    """Return the manifest path for one persisted project collection."""
    return (
        vector_db_dir.parent
        / "projects"
        / _safe_collection_name(collection_name)
        / "manifest.json"
    )


def write_project_manifest(
    *,
    settings: Settings,
    collection_name: str,
    project_path: Path | None,
    pdf_path: Path | None,
    total_files: int,
    file_type_counts: dict[str, int],
    paper_chunks: int,
    code_chunks: int,
    doc_chunks: int,
    log_chunks: int,
    indexed_sources: list[str],
    persisted_vectors: int,
) -> Path:
    """Write project index metadata next to local index storage."""
    manifest_path = project_manifest_path(
        vector_db_dir=settings.vector_db_dir,
        collection_name=collection_name,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_path": project_path.as_posix() if project_path else None,
        "pdf_path": pdf_path.as_posix() if pdf_path else None,
        "collection_name": collection_name,
        "vector_store": settings.vector_store,
        "vector_db_dir": settings.vector_db_dir.as_posix(),
        "embedding_provider": settings.embedding_provider,
        "embedding_model": _embedding_model_name(),
        "total_files": total_files,
        "file_type_counts": file_type_counts,
        "paper_chunks": paper_chunks,
        "code_chunks": code_chunks,
        "doc_chunks": doc_chunks,
        "log_chunks": log_chunks,
        "indexed_sources": indexed_sources,
        "persisted_vectors": persisted_vectors,
    }

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return manifest_path


def read_project_manifest(manifest_path: Path) -> dict[str, Any]:
    """Read a project index manifest JSON file."""
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _safe_collection_name(collection_name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", collection_name.strip())

    return normalized or "papercode_documents"


def _embedding_model_name() -> str:
    import os

    return os.getenv("PAPERCODE_EMBEDDING_MODEL", "")
