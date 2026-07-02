from dataclasses import dataclass

from papercode_agent.retrieval.code_retriever import CodeSearchResult
from papercode_agent.retrieval.paper_retriever import PaperSearchResult
from papercode_agent.retrieval.doc_retriever import DocSearchResult
from papercode_agent.retrieval.log_retriever import LogSearchResult

@dataclass(frozen=True)
class VerificationResult:
    """Result of checking whether an answer has enough evidence."""

    is_supported: bool
    missing_evidence: list[str]
    need_more_evidence: bool
    confidence: float


# 检验 论文+代码 回答方法是否准确
class AnswerVerifier:
    """Verify whether retrieved evidence is enough for an answer."""

    def verify_alignment_evidence(
        self,
        paper_results: list[PaperSearchResult],
        code_results: list[CodeSearchResult],
    ) -> VerificationResult:
        """Check whether paper-code alignment evidence is sufficient."""
        missing_evidence: list[str] = []

        if not paper_results:
            missing_evidence.append("paper")

        if not code_results:
            missing_evidence.append("code")

        is_supported = not missing_evidence
        confidence = self._estimate_confidence(paper_results, code_results)

        return VerificationResult(
            is_supported=is_supported,
            missing_evidence=missing_evidence,
            need_more_evidence=not is_supported,
            confidence=confidence,
        )

    def _estimate_confidence(
        self,
        paper_results: list[PaperSearchResult],
        code_results: list[CodeSearchResult],
    ) -> float:
        if not paper_results or not code_results:
            return 0.0

        best_paper_score = paper_results[0].score
        best_code_score = code_results[0].score

        return min((best_paper_score + best_code_score) / 2, 1.0)

    # 检验 论文 回答方法是否准确
    def verify_paper_evidence(
        self,
        paper_results: list[PaperSearchResult],
    ) -> VerificationResult:
        """Check whether paper evidence is sufficient."""
        if not paper_results:
            return VerificationResult(
                is_supported=False,
                missing_evidence=["paper"],
                need_more_evidence=True,
                confidence=0.0,
            )

        return VerificationResult(
            is_supported=True,
            missing_evidence=[],
            need_more_evidence=False,
            confidence=min(paper_results[0].score, 1.0),
        )

    # 检验 代码 回答方法是否准确
    def verify_code_evidence(
        self,
        code_results: list[CodeSearchResult],
    ) -> VerificationResult:
        """Check whether code evidence is sufficient."""
        if not code_results:
            return VerificationResult(
                is_supported=False,
                missing_evidence=["code"],
                need_more_evidence=True,
                confidence=0.0,
            )

        return VerificationResult(
            is_supported=True,
            missing_evidence=[],
            need_more_evidence=False,
            confidence=min(code_results[0].score, 1.0),
        )

    def verify_doc_evidence(
        self,
        doc_results: list[DocSearchResult],
    ) -> VerificationResult:
        """Check whether documentation evidence is sufficient."""
        if not doc_results:
            return VerificationResult(
                is_supported=False,
                missing_evidence=["doc"],
                need_more_evidence=True,
                confidence=0.0,
            )

        return VerificationResult(
            is_supported=True,
            missing_evidence=[],
            need_more_evidence=False,
            confidence=min(doc_results[0].score, 1.0),
        )

    def verify_experiment_evidence(
        self,
        doc_results: list[DocSearchResult],
        log_results: list[LogSearchResult],
    ) -> VerificationResult:
        """Check whether experiment evidence is sufficient."""
        if not doc_results and not log_results:
            return VerificationResult(
                is_supported=False,
                missing_evidence=["doc", "log"],
                need_more_evidence=True,
                confidence=0.0,
            )

        scores = [result.score for result in doc_results + log_results]
        return VerificationResult(
            is_supported=True,
            missing_evidence=[],
            need_more_evidence=False,
            confidence=min(max(scores), 1.0),
        )

    def verify_debug_evidence(
        self,
        code_results: list[CodeSearchResult],
        log_results: list[LogSearchResult],
    ) -> VerificationResult:
        """Check whether debug evidence is sufficient."""
        if not code_results and not log_results:
            return VerificationResult(
                is_supported=False,
                missing_evidence=["code", "log"],
                need_more_evidence=True,
                confidence=0.0,
            )

        scores = [result.score for result in code_results + log_results]
        return VerificationResult(
            is_supported=True,
            missing_evidence=[],
            need_more_evidence=False,
            confidence=min(max(scores), 1.0),
        )
