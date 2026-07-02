from papercode_agent.generation.answer_generator import AnswerGenerator
from papercode_agent.llm.deepseek_client import ChatMessage, DeepSeekClient
from papercode_agent.retrieval.code_retriever import CodeSearchResult
from papercode_agent.retrieval.doc_retriever import DocSearchResult
from papercode_agent.retrieval.log_retriever import LogSearchResult
from papercode_agent.retrieval.paper_retriever import PaperSearchResult


class LLMAnswerGenerator:
    """Generate evidence-grounded answers with optional LLM enhancement."""

    def __init__(
        self,
        fallback_generator: AnswerGenerator | None = None,
        llm_client: DeepSeekClient | None = None,
    ) -> None:
        self._fallback_generator = fallback_generator or AnswerGenerator()
        self._llm_client = llm_client or DeepSeekClient()

    def generate_alignment_answer(
        self,
        query: str,
        paper_results: list[PaperSearchResult],
        code_results: list[CodeSearchResult],
        doc_results: list[DocSearchResult] | None = None,
    ) -> str:
        draft = self._fallback_generator.generate_alignment_answer(
            query=query,
            paper_results=paper_results,
            code_results=code_results,
            doc_results=doc_results,
        )
        return self._enhance_with_llm(query=query, draft=draft)

    def generate_system_answer(self, query: str) -> str:
        """Generate an identity/capability answer with optional LLM enhancement."""
        draft = self._fallback_generator.generate_system_answer(query=query)
        return self._enhance_with_llm(query=query, draft=draft)

    def generate_chitchat_answer(self, query: str) -> str:
        """Generate a casual answer with optional LLM enhancement."""
        draft = self._fallback_generator.generate_chitchat_answer(query=query)
        return self._enhance_with_llm(query=query, draft=draft)

    def generate_paper_answer(
        self,
        query: str,
        paper_results: list[PaperSearchResult],
    ) -> str:
        draft = self._fallback_generator.generate_paper_answer(
            query=query,
            paper_results=paper_results,
        )
        return self._enhance_with_llm(query=query, draft=draft)

    def generate_code_answer(
        self,
        query: str,
        code_results: list[CodeSearchResult],
    ) -> str:
        draft = self._fallback_generator.generate_code_answer(
            query=query,
            code_results=code_results,
        )
        return self._enhance_with_llm(query=query, draft=draft)

    def generate_doc_answer(
        self,
        query: str,
        doc_results: list[DocSearchResult],
    ) -> str:
        draft = self._fallback_generator.generate_doc_answer(
            query=query,
            doc_results=doc_results,
        )
        return self._enhance_with_llm(query=query, draft=draft)

    def generate_experiment_answer(
        self,
        query: str,
        doc_results: list[DocSearchResult],
        log_results: list[LogSearchResult],
    ) -> str:
        draft = self._fallback_generator.generate_experiment_answer(
            query=query,
            doc_results=doc_results,
            log_results=log_results,
        )
        return self._enhance_with_llm(query=query, draft=draft)

    def generate_debug_answer(
        self,
        query: str,
        code_results: list[CodeSearchResult],
        log_results: list[LogSearchResult],
    ) -> str:
        draft = self._fallback_generator.generate_debug_answer(
            query=query,
            code_results=code_results,
            log_results=log_results,
        )
        return self._enhance_with_llm(query=query, draft=draft)

    def _enhance_with_llm(self, query: str, draft: str) -> str:
        messages = [
            ChatMessage(
                role="system",
                content=(
                    "你是一个严谨的论文-源码分析助手。"
                    "只能基于用户提供的证据草稿回答。"
                    "不要编造不存在的论文页码、函数名、文件路径或实验结果。"
                    "如果证据不足，必须明确说明。"
                    "回答必须保留证据来源。"
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"用户问题：{query}\n\n"
                    f"证据草稿：\n{draft}\n\n"
                    "请在不增加无证据断言的前提下，整理成清晰回答。"
                ),
            ),
        ]

        return self._llm_client.generate(messages)
