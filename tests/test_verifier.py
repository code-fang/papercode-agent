from pathlib import Path

from papercode_agent.generation.verifier import AnswerVerifier
from papercode_agent.ingestion.code_parser import CodeChunk
from papercode_agent.ingestion.paper_parser import PaperChunk
from papercode_agent.retrieval.code_retriever import CodeSearchResult
from papercode_agent.retrieval.paper_retriever import PaperSearchResult
from papercode_agent.ingestion.doc_parser import DocChunk
from papercode_agent.ingestion.log_parser import LogChunk
from papercode_agent.retrieval.doc_retriever import DocSearchResult
from papercode_agent.retrieval.log_retriever import LogSearchResult

def test_verify_alignment_evidence_passes_when_paper_and_code_exist() -> None:
    paper_results = [
        PaperSearchResult(
            chunk=PaperChunk(
                paper_id="paper",
                page=1,
                chunk_id="paper_p1_c1",
                text="paper evidence",
            ),
            score=0.8,
        )
    ]
    code_results = [
        CodeSearchResult(
            chunk=CodeChunk(
                file_path=Path("models/graphcnn.py"),
                language="python",
                symbol_name="GraphCNN",
                symbol_type="class",
                start_line=1,
                end_line=10,
                text="code evidence",
            ),
            score=0.6,
        )
    ]

    result = AnswerVerifier().verify_alignment_evidence(
        paper_results=paper_results,
        code_results=code_results,
    )

    assert result.is_supported is True
    assert result.missing_evidence == []
    assert result.need_more_evidence is False
    assert result.confidence == 0.7


def test_verify_alignment_evidence_requires_paper_evidence() -> None:
    result = AnswerVerifier().verify_alignment_evidence(
        paper_results=[],
        code_results=[
            CodeSearchResult(
                chunk=CodeChunk(
                    file_path=Path("models/graphcnn.py"),
                    language="python",
                    symbol_name="GraphCNN",
                    symbol_type="class",
                    start_line=1,
                    end_line=10,
                    text="code evidence",
                ),
                score=1.0,
            )
        ],
    )

    assert result.is_supported is False
    assert result.missing_evidence == ["paper"]
    assert result.need_more_evidence is True
    assert result.confidence == 0.0


def test_verify_alignment_evidence_requires_code_evidence() -> None:
    result = AnswerVerifier().verify_alignment_evidence(
        paper_results=[
            PaperSearchResult(
                chunk=PaperChunk(
                    paper_id="paper",
                    page=1,
                    chunk_id="paper_p1_c1",
                    text="paper evidence",
                ),
                score=1.0,
            )
        ],
        code_results=[],
    )

    assert result.is_supported is False
    assert result.missing_evidence == ["code"]
    assert result.need_more_evidence is True
    assert result.confidence == 0.0


def test_verify_paper_evidence_passes_with_paper_results() -> None:
    result = AnswerVerifier().verify_paper_evidence(
        [
            PaperSearchResult(
                chunk=PaperChunk(
                    paper_id="paper",
                    page=1,
                    chunk_id="paper_p1_c1",
                    text="paper evidence",
                ),
                score=0.8,
            )
        ]
    )

    assert result.is_supported is True
    assert result.missing_evidence == []
    assert result.need_more_evidence is False
    assert result.confidence == 0.8


def test_verify_code_evidence_passes_with_code_results() -> None:
    result = AnswerVerifier().verify_code_evidence(
        [
            CodeSearchResult(
                chunk=CodeChunk(
                    file_path=Path("models/graphcnn.py"),
                    language="python",
                    symbol_name="GraphCNN",
                    symbol_type="class",
                    start_line=1,
                    end_line=10,
                    text="code evidence",
                ),
                score=0.9,
            )
        ]
    )

    assert result.is_supported is True
    assert result.missing_evidence == []
    assert result.need_more_evidence is False
    assert result.confidence == 0.9


def test_verify_doc_evidence_passes_with_doc_results() -> None:
    result = AnswerVerifier().verify_doc_evidence(
        [
            DocSearchResult(
                chunk=DocChunk(
                    file_path=Path("README.md"),
                    section="README",
                    text="doc evidence",
                ),
                score=0.8,
            )
        ]
    )

    assert result.is_supported is True
    assert result.missing_evidence == []
    assert result.need_more_evidence is False
    assert result.confidence == 0.8


def test_verify_experiment_evidence_passes_with_log_results() -> None:
    result = AnswerVerifier().verify_experiment_evidence(
        doc_results=[],
        log_results=[
            LogSearchResult(
                chunk=LogChunk(
                    file_path=Path("scripts/run.sh"),
                    line_start=1,
                    line_end=1,
                    text="python main.py",
                ),
                score=0.9,
            )
        ],
    )

    assert result.is_supported is True
    assert result.missing_evidence == []
    assert result.need_more_evidence is False
    assert result.confidence == 0.9


def test_verify_experiment_evidence_requires_doc_or_log_results() -> None:
    result = AnswerVerifier().verify_experiment_evidence(
        doc_results=[],
        log_results=[],
    )

    assert result.is_supported is False
    assert result.missing_evidence == ["doc", "log"]
    assert result.need_more_evidence is True
    assert result.confidence == 0.0


def test_verify_debug_evidence_passes_with_code_or_log_results() -> None:
    result = AnswerVerifier().verify_debug_evidence(
        code_results=[],
        log_results=[
            LogSearchResult(
                chunk=LogChunk(
                    file_path=Path("logs/run.log"),
                    line_start=1,
                    line_end=1,
                    text="RuntimeError",
                ),
                score=0.7,
            )
        ],
    )

    assert result.is_supported is True
    assert result.missing_evidence == []
    assert result.need_more_evidence is False
    assert result.confidence == 0.7
