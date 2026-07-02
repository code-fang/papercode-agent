from dataclasses import dataclass, replace
from pathlib import Path

from papercode_agent.ingestion.code_parser import CodeChunk, CodeParser
from papercode_agent.ingestion.doc_parser import DocChunk, DocParser
from papercode_agent.ingestion.log_parser import LogChunk, LogParser
from papercode_agent.ingestion.paper_parser import PaperChunk, PaperParser
from papercode_agent.ingestion.scanner import ProjectScanner
from papercode_agent.indexing.chroma_index import ChromaStoredDocument, ChromaVectorIndex
from papercode_agent.indexing.embedding_factory import build_embedding_model
from papercode_agent.indexing.manifest import write_project_manifest
from papercode_agent.indexing.vector_index import VectorDocument
from papercode_agent.retrieval.hybrid_retriever import (
    RetrievalDocument,
    code_chunks_to_documents,
    doc_chunks_to_documents,
    log_chunks_to_documents,
    paper_chunks_to_documents,
)


@dataclass(frozen=True)
class ProjectIndexSummary:
    """Summary of parsed chunks that are ready for retrieval/indexing."""

    total_files: int
    file_type_counts: dict[str, int]
    paper_chunks: int
    code_chunks: int
    doc_chunks: int
    log_chunks: int
    indexed_sources: list[str]
    persisted_vectors: int = 0
    manifest_path: str | None = None


def summarize_project_files(project_path: Path) -> ProjectIndexSummary:
    """Scan a project directory and return file type counts only."""
    files = ProjectScanner().scan(project_path)
    file_type_counts: dict[str, int] = {}

    for project_file in files:
        file_type_counts[project_file.file_type] = (
            file_type_counts.get(project_file.file_type, 0) + 1
        )

    return ProjectIndexSummary(
        total_files=len(files),
        file_type_counts=file_type_counts,
        paper_chunks=0,
        code_chunks=0,
        doc_chunks=0,
        log_chunks=0,
        indexed_sources=[],
    )


def build_project_index_summary(
    project_path: Path | None = None,
    pdf_path: Path | None = None,
) -> ProjectIndexSummary:
    """Parse project assets and summarize chunks prepared for RAG retrieval."""
    if project_path is None and pdf_path is None:
        raise ValueError("project_path or pdf_path is required.")

    files = ProjectScanner().scan(project_path) if project_path is not None else []
    file_type_counts: dict[str, int] = {}

    for project_file in files:
        file_type_counts[project_file.file_type] = (
            file_type_counts.get(project_file.file_type, 0) + 1
        )

    paper_paths = {
        project_file.path.resolve()
        for project_file in files
        if project_file.file_type == "paper"
    }

    if pdf_path is not None:
        paper_paths.add(pdf_path.resolve())

    paper_chunks: list[PaperChunk] = []
    paper_parser = PaperParser()

    for paper_path in sorted(paper_paths):
        paper_chunks.extend(paper_parser.parse_chunks(paper_path))

    code_chunks = parse_project_code(project_path) if project_path is not None else []
    doc_chunks = parse_project_docs(project_path) if project_path is not None else []
    log_chunks = parse_project_logs(project_path) if project_path is not None else []

    indexed_sources = _collect_indexed_sources(
        paper_paths=paper_paths,
        code_chunks=code_chunks,
        doc_chunks=doc_chunks,
        log_chunks=log_chunks,
    )

    return ProjectIndexSummary(
        total_files=len(files),
        file_type_counts=file_type_counts,
        paper_chunks=len(paper_chunks),
        code_chunks=len(code_chunks),
        doc_chunks=len(doc_chunks),
        log_chunks=len(log_chunks),
        indexed_sources=indexed_sources,
    )


def build_persistent_project_index(
    project_path: Path | None = None,
    pdf_path: Path | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
) -> ProjectIndexSummary:
    """Parse project assets, embed chunks, and persist vectors to ChromaDB."""
    from papercode_agent.config import load_settings

    settings = load_settings()

    if persist_dir is None or collection_name is None:
        if persist_dir is None:
            persist_dir = settings.vector_db_dir

        if collection_name is None:
            collection_name = settings.vector_collection_name

    settings = replace(settings, vector_store="chroma", vector_db_dir=persist_dir)

    parsed = _parse_project_assets(project_path=project_path, pdf_path=pdf_path)
    documents = _retrieval_documents_from_assets(
        paper_chunks=parsed.paper_chunks,
        code_chunks=parsed.code_chunks,
        doc_chunks=parsed.doc_chunks,
        log_chunks=parsed.log_chunks,
    )

    embedding_model = build_embedding_model()
    embeddings = embedding_model.embed_documents(
        [document.search_text or document.text for document in documents]
    )

    vector_index = ChromaVectorIndex(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    vector_index.upsert(
        documents=[
            ChromaStoredDocument(
                document=VectorDocument(
                    document_id=document.source_id,
                    text=document.text,
                    payload=document,
                ),
                metadata=_chroma_metadata(document),
            )
            for document in documents
        ],
        embeddings=embeddings,
    )

    summary = _project_index_summary_from_assets(parsed)
    manifest_path = write_project_manifest(
        settings=settings,
        collection_name=collection_name,
        project_path=project_path,
        pdf_path=pdf_path,
        total_files=summary.total_files,
        file_type_counts=summary.file_type_counts,
        paper_chunks=summary.paper_chunks,
        code_chunks=summary.code_chunks,
        doc_chunks=summary.doc_chunks,
        log_chunks=summary.log_chunks,
        indexed_sources=summary.indexed_sources,
        persisted_vectors=vector_index.count(),
    )

    return ProjectIndexSummary(
        total_files=summary.total_files,
        file_type_counts=summary.file_type_counts,
        paper_chunks=summary.paper_chunks,
        code_chunks=summary.code_chunks,
        doc_chunks=summary.doc_chunks,
        log_chunks=summary.log_chunks,
        indexed_sources=summary.indexed_sources,
        persisted_vectors=vector_index.count(),
        manifest_path=manifest_path.as_posix(),
    )


def parse_project_code(project_path: Path) -> list[CodeChunk]:
    """Parse all supported code files in a project directory."""
    scanner = ProjectScanner()
    code_files = [
        project_file
        for project_file in scanner.scan(project_path)
        if project_file.file_type == "code"
    ]

    parser = CodeParser()
    chunks: list[CodeChunk] = []

    for code_file in code_files:
        chunks.extend(parser.parse(code_file.path))

    return chunks


def parse_project_docs(project_path: Path) -> list[DocChunk]:
    """Parse supported project documentation and config files."""
    scanner = ProjectScanner()
    doc_files = [
        project_file
        for project_file in scanner.scan(project_path)
        if project_file.file_type in {"doc", "config"}
    ]

    parser = DocParser()
    chunks: list[DocChunk] = []

    for doc_file in doc_files:
        chunks.extend(parser.parse(doc_file.path))

    return chunks


def parse_project_logs(project_path: Path) -> list[LogChunk]:
    """Parse supported project logs, scripts, and result files."""
    scanner = ProjectScanner()
    log_files = [
        project_file
        for project_file in scanner.scan(project_path)
        if project_file.file_type in {"log", "script", "result"}
    ]

    parser = LogParser()
    chunks: list[LogChunk] = []

    for log_file in log_files:
        chunks.extend(parser.parse(log_file.path))

    return chunks


def _collect_indexed_sources(
    paper_paths: set[Path],
    code_chunks: list[CodeChunk],
    doc_chunks: list[DocChunk],
    log_chunks: list[LogChunk],
) -> list[str]:
    sources = {path.as_posix() for path in paper_paths}

    sources.update(chunk.file_path.as_posix() for chunk in code_chunks)
    sources.update(chunk.file_path.as_posix() for chunk in doc_chunks)
    sources.update(chunk.file_path.as_posix() for chunk in log_chunks)

    return sorted(sources)


@dataclass(frozen=True)
class ParsedProjectAssets:
    files_count: int
    file_type_counts: dict[str, int]
    paper_paths: set[Path]
    paper_chunks: list[PaperChunk]
    code_chunks: list[CodeChunk]
    doc_chunks: list[DocChunk]
    log_chunks: list[LogChunk]


def _parse_project_assets(
    project_path: Path | None = None,
    pdf_path: Path | None = None,
) -> ParsedProjectAssets:
    if project_path is None and pdf_path is None:
        raise ValueError("project_path or pdf_path is required.")

    files = ProjectScanner().scan(project_path) if project_path is not None else []
    file_type_counts: dict[str, int] = {}

    for project_file in files:
        file_type_counts[project_file.file_type] = (
            file_type_counts.get(project_file.file_type, 0) + 1
        )

    paper_paths = {
        project_file.path.resolve()
        for project_file in files
        if project_file.file_type == "paper"
    }

    if pdf_path is not None:
        paper_paths.add(pdf_path.resolve())

    paper_chunks: list[PaperChunk] = []
    paper_parser = PaperParser()

    for paper_path in sorted(paper_paths):
        paper_chunks.extend(paper_parser.parse_chunks(paper_path))

    return ParsedProjectAssets(
        files_count=len(files),
        file_type_counts=file_type_counts,
        paper_paths=paper_paths,
        paper_chunks=paper_chunks,
        code_chunks=parse_project_code(project_path) if project_path is not None else [],
        doc_chunks=parse_project_docs(project_path) if project_path is not None else [],
        log_chunks=parse_project_logs(project_path) if project_path is not None else [],
    )


def _project_index_summary_from_assets(
    assets: ParsedProjectAssets,
) -> ProjectIndexSummary:
    indexed_sources = _collect_indexed_sources(
        paper_paths=assets.paper_paths,
        code_chunks=assets.code_chunks,
        doc_chunks=assets.doc_chunks,
        log_chunks=assets.log_chunks,
    )

    return ProjectIndexSummary(
        total_files=assets.files_count,
        file_type_counts=assets.file_type_counts,
        paper_chunks=len(assets.paper_chunks),
        code_chunks=len(assets.code_chunks),
        doc_chunks=len(assets.doc_chunks),
        log_chunks=len(assets.log_chunks),
        indexed_sources=indexed_sources,
    )


def _retrieval_documents_from_assets(
    paper_chunks: list[PaperChunk],
    code_chunks: list[CodeChunk],
    doc_chunks: list[DocChunk],
    log_chunks: list[LogChunk],
) -> list[RetrievalDocument]:
    documents: list[RetrievalDocument] = []
    documents.extend(paper_chunks_to_documents(paper_chunks))
    documents.extend(code_chunks_to_documents(code_chunks))
    documents.extend(doc_chunks_to_documents(doc_chunks))
    documents.extend(log_chunks_to_documents(log_chunks))

    return documents


def _chroma_metadata(document: RetrievalDocument) -> dict[str, str | int | float | bool]:
    metadata: dict[str, str | int | float | bool] = {
        "source_type": document.source_type,
        "source_id": document.source_id,
    }

    for key, value in document.metadata.items():
        metadata[key] = value

    return metadata
