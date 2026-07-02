from pathlib import Path
from typing import cast

from papercode_agent.config import load_settings
from papercode_agent.graph.state import Evidence
from papercode_agent.indexing.bm25_index import BM25Index, IndexedDocument
from papercode_agent.indexing.chroma_index import ChromaVectorIndex, Metadata
from papercode_agent.indexing.embedding_factory import build_embedding_model
from papercode_agent.indexing.vector_index import VectorDocument
from papercode_agent.ingestion.paper_parser import PaperParser
from papercode_agent.ingestion.project_loader import (
    parse_project_code,
    parse_project_docs,
    parse_project_logs,
)
from papercode_agent.retrieval.hybrid_retriever import (
    HybridRetriever,
    RetrievalDocument,
    code_chunks_to_documents,
    doc_chunks_to_documents,
    log_chunks_to_documents,
    paper_chunks_to_documents,
)
from papercode_agent.retrieval.reranker import rerank_evidence


def paper_search_tool(pdf_path: Path, query: str, top_k: int = 3) -> list[Evidence]:
    """Search paper PDF evidence."""
    if _uses_persistent_vector_store():
        return _search_persisted_vectors(query, top_k, ["paper"])

    chunks = PaperParser().parse_chunks(pdf_path)
    documents = paper_chunks_to_documents(chunks)

    return _search_documents(documents, query, top_k, ["paper"])


def code_search_tool(project_path: Path, query: str, top_k: int = 3) -> list[Evidence]:
    """Search source code evidence."""
    if _uses_persistent_vector_store():
        return _search_persisted_vectors(query, top_k, ["code"])

    chunks = parse_project_code(project_path)
    documents = code_chunks_to_documents(chunks)

    return _search_documents(documents, query, top_k, ["code"])


def doc_search_tool(project_path: Path, query: str, top_k: int = 3) -> list[Evidence]:
    """Search project documentation evidence."""
    if _uses_persistent_vector_store():
        return _search_persisted_vectors(query, top_k, ["doc"])

    chunks = parse_project_docs(project_path)
    documents = doc_chunks_to_documents(chunks)

    return _search_documents(documents, query, top_k, ["doc"])


def log_search_tool(project_path: Path, query: str, top_k: int = 3) -> list[Evidence]:
    """Search logs, scripts, and result files."""
    if _uses_persistent_vector_store():
        return _search_persisted_vectors(query, top_k, ["log"])

    chunks = parse_project_logs(project_path)
    documents = log_chunks_to_documents(chunks)

    return _search_documents(documents, query, top_k, ["log"])


def hybrid_search_tool(
    query: str,
    project_path: Path | None = None,
    pdf_path: Path | None = None,
    top_k: int = 3,
    source_types: list[str] | None = None,
) -> list[Evidence]:
    """Search paper, code, docs, and logs through the hybrid retriever."""
    if _uses_persistent_vector_store():
        return _search_persisted_vectors(query, top_k, source_types)

    documents = []

    if pdf_path is not None:
        paper_chunks = PaperParser().parse_chunks(pdf_path)
        documents.extend(paper_chunks_to_documents(paper_chunks))

    if project_path is not None:
        documents.extend(code_chunks_to_documents(parse_project_code(project_path)))
        documents.extend(doc_chunks_to_documents(parse_project_docs(project_path)))
        documents.extend(log_chunks_to_documents(parse_project_logs(project_path)))

    return _search_documents(
        documents=documents,
        query=query,
        top_k=top_k,
        source_types=source_types,
    )


def _uses_persistent_vector_store() -> bool:
    settings = load_settings()

    return settings.vector_store.strip().lower() in {"chroma", "chromadb"}


def _search_persisted_vectors(
    query: str,
    top_k: int,
    source_types: list[str] | None,
) -> list[Evidence]:
    settings = load_settings()
    embedding_model = build_embedding_model(settings)
    query_embedding = embedding_model.embed_query(query)
    index: ChromaVectorIndex[Metadata] = ChromaVectorIndex(
        persist_dir=settings.vector_db_dir,
        collection_name=settings.vector_collection_name,
    )

    selected_source_types: list[str | None] = source_types or [
        "paper",
        "code",
        "doc",
        "log",
    ]
    evidence: list[Evidence] = []

    for source_type in selected_source_types:
        vector_results = index.search(
            query_embedding=query_embedding,
            top_k=top_k,
            source_type=source_type,
        )
        documents = index.documents(source_type=source_type)
        bm25_results = BM25Index(
            [
                IndexedDocument(
                    document_id=document.document_id,
                    text=_persistent_document_search_text(document),
                    payload=document,
                )
                for document in documents
            ]
        ).search(query, top_k=top_k)
        evidence.extend(_fuse_persisted_results(vector_results, bm25_results, top_k))

    evidence.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)

    return rerank_evidence(query, evidence, top_k)


def _fuse_persisted_results(vector_results, bm25_results, top_k: int) -> list[Evidence]:
    vector_by_id = {
        result.document.document_id: result for result in vector_results
    }
    bm25_by_id = {
        result.document.document_id: result for result in bm25_results
    }
    document_ids = set(vector_by_id) | set(bm25_by_id)
    scored_results = []

    for document_id in document_ids:
        vector_result = vector_by_id.get(document_id)
        bm25_result = bm25_by_id.get(document_id)
        document = (
            vector_result.document
            if vector_result is not None
            else bm25_result.document.payload
        )
        score = 0.0

        if vector_result is not None:
            score += 0.4 * vector_result.score

        if bm25_result is not None:
            score += 0.6 * bm25_result.score

        scored_results.append((document, score))

    scored_results.sort(key=lambda item: item[1], reverse=True)

    if not scored_results:
        return []

    top_score = scored_results[0][1]

    return [
        _persistent_document_to_evidence(document, score / top_score)
        for document, score in scored_results[:top_k]
        if top_score > 0
    ]


def _persistent_document_to_evidence(
    document: VectorDocument[Metadata],
    score: float,
) -> Evidence:
    metadata = document.payload
    item = {
        "source_type": str(metadata.get("source_type", "")),
        "source_id": str(metadata.get("source_id", document.document_id)),
        **metadata,
        "text": document.text,
        "score": score,
    }

    return cast(Evidence, item)


def _persistent_document_search_text(document: VectorDocument[Metadata]) -> str:
    metadata_text = " ".join(str(value) for value in document.payload.values())

    return "\n".join([metadata_text, document.text])


def _search_documents(
    documents: list[RetrievalDocument],
    query: str,
    top_k: int,
    source_types: list[str] | None,
) -> list[Evidence]:
    results = HybridRetriever(
        documents,
        embedding_model=build_embedding_model(),
    ).search_by_source(
        query=query,
        top_k_per_source=top_k,
        source_types=source_types,
    )

    evidence = [cast(Evidence, result.to_evidence()) for result in results]

    return rerank_evidence(query, evidence, top_k)
