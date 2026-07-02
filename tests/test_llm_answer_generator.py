from pathlib import Path

from papercode_agent.generation.llm_answer_generator import LLMAnswerGenerator
from papercode_agent.ingestion.code_parser import CodeChunk
from papercode_agent.llm.deepseek_client import ChatMessage
from papercode_agent.retrieval.code_retriever import CodeSearchResult


class FakeLLMClient:
    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []

    def generate(self, messages: list[ChatMessage], temperature: float = 0.2) -> str:
        self.messages = messages
        return "LLM enhanced answer"


def test_llm_answer_generator_calls_llm_with_draft() -> None:
    fake_client = FakeLLMClient()
    generator = LLMAnswerGenerator(llm_client=fake_client)

    answer = generator.generate_code_answer(
        query="GraphCNN 在哪里？",
        code_results=[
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
        ],
    )

    assert answer == "LLM enhanced answer"
    assert fake_client.messages
    assert fake_client.messages[0].role == "system"
    assert "models/graphcnn.py" in fake_client.messages[1].content
    assert "GraphCNN" in fake_client.messages[1].content