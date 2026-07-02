from pathlib import Path

from papercode_agent.generation.answer_generator import AnswerGenerator
from papercode_agent.ingestion.code_parser import CodeChunk
from papercode_agent.ingestion.paper_parser import PaperChunk
from papercode_agent.retrieval.code_retriever import CodeSearchResult
from papercode_agent.retrieval.paper_retriever import PaperSearchResult
from papercode_agent.ingestion.doc_parser import DocChunk
from papercode_agent.ingestion.log_parser import LogChunk
from papercode_agent.retrieval.doc_retriever import DocSearchResult
from papercode_agent.retrieval.log_retriever import LogSearchResult


def test_generate_alignment_answer_includes_paper_and_code_evidence() -> None:
    paper_results = [
        PaperSearchResult(
            chunk=PaperChunk(
                paper_id="paper",
                page=3,
                chunk_id="paper_p3_c1",
                text="Graph pooling aggregates node representations.",
            ),
            score=1.0,
        )
    ]
    code_results = [
        CodeSearchResult(
            chunk=CodeChunk(
                file_path=Path("models/graphcnn.py"),
                language="python",
                symbol_name="__preprocess_graphpool",
                symbol_type="function",
                start_line=111,
                end_line=136,
                text="create sum or average pooling sparse matrix",
            ),
            score=1.0,
        )
    ]
    doc_results = [
        DocSearchResult(
            chunk=DocChunk(
                file_path=Path("README.md"),
                section="README",
                text="Use graph pooling in the model implementation.",
            ),
            score=0.7,
        )
    ]

    answer = AnswerGenerator().generate_alignment_answer(
        query="graph pooling",
        paper_results=paper_results,
        code_results=code_results,
        doc_results=doc_results,
    )

    assert "结论：" in answer
    assert "论文依据：" in answer
    assert "代码依据：" in answer
    assert "page=3" in answer
    assert "models/graphcnn.py" in answer
    assert "__preprocess_graphpool" in answer
    assert "项目文档依据：" in answer
    assert "README.md" in answer


def test_generate_alignment_answer_reports_insufficient_evidence() -> None:
    answer = AnswerGenerator().generate_alignment_answer(
        query="unknown concept",
        paper_results=[],
        code_results=[],
    )

    assert "当前证据不足" in answer
    assert "未检索到相关论文证据" in answer
    assert "未检索到相关代码证据" in answer
    assert "未检索到相关项目文档证据" in answer


def test_generate_paper_answer_does_not_require_code_evidence() -> None:
    paper_results = [
        PaperSearchResult(
            chunk=PaperChunk(
                paper_id="paper",
                page=1,
                chunk_id="paper_p1_c1",
                text="This paper studies graph neural networks.",
            ),
            score=1.0,
        )
    ]

    answer = AnswerGenerator().generate_paper_answer(
        query="paper contribution",
        paper_results=paper_results,
    )

    assert "论文依据：" in answer
    assert "page=1" in answer
    assert "当前回答不需要代码证据" in answer


def test_generate_code_answer_does_not_require_paper_evidence() -> None:
    code_results = [
        CodeSearchResult(
            chunk=CodeChunk(
                file_path=Path("models/graphcnn.py"),
                language="python",
                symbol_name="GraphCNN",
                symbol_type="class",
                start_line=1,
                end_line=10,
                text="class GraphCNN: pass",
            ),
            score=1.0,
        )
    ]

    answer = AnswerGenerator().generate_code_answer(
        query="GraphCNN class",
        code_results=code_results,
    )

    assert "代码依据：" in answer
    assert "GraphCNN" in answer
    assert "当前回答不需要论文证据" in answer


def test_generate_doc_answer_uses_document_evidence() -> None:
    doc_results = [
        DocSearchResult(
            chunk=DocChunk(
                file_path=Path("README.md"),
                section="README",
                text="Run experiments with python main.py",
            ),
            score=1.0,
        )
    ]

    answer = AnswerGenerator().generate_doc_answer(
        query="如何运行实验？",
        doc_results=doc_results,
    )

    assert "项目文档依据：" in answer
    assert "README.md" in answer
    assert "python main.py" in answer


def test_generate_experiment_answer_uses_log_evidence() -> None:
    log_results = [
        LogSearchResult(
            chunk=LogChunk(
                file_path=Path("scripts/run.sh"),
                line_start=1,
                line_end=1,
                text="python main.py --dataset MUTAG",
            ),
            score=1.0,
        )
    ]

    answer = AnswerGenerator().generate_experiment_answer(
        query="如何运行实验？",
        doc_results=[],
        log_results=log_results,
    )

    assert "实验/日志依据：" in answer
    assert "scripts/run.sh" in answer
    assert "--dataset MUTAG" in answer


def test_generate_debug_answer_uses_code_and_log_evidence() -> None:
    code_results = [
        CodeSearchResult(
            chunk=CodeChunk(
                file_path=Path("main.py"),
                language="python",
                symbol_name="main",
                symbol_type="function",
                start_line=1,
                end_line=3,
                text="def main(): pass",
            ),
            score=0.8,
        )
    ]
    log_results = [
        LogSearchResult(
            chunk=LogChunk(
                file_path=Path("logs/run.log"),
                line_start=1,
                line_end=1,
                text="RuntimeError: failed to load dataset",
            ),
            score=1.0,
        )
    ]

    answer = AnswerGenerator().generate_debug_answer(
        query="运行时报错",
        code_results=code_results,
        log_results=log_results,
    )

    assert "代码依据：" in answer
    assert "实验/日志依据：" in answer
    assert "RuntimeError" in answer
