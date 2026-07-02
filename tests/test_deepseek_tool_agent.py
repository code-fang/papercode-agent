from pathlib import Path
from types import SimpleNamespace
import json

from papercode_agent.config import Settings
from papercode_agent.llm.deepseek_tool_agent import (
    DeepSeekToolCallingAgent,
    ToolAgentContext,
)


class FakeCompletions:
    def __init__(self) -> None:
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)

        if len(self.calls) == 1:
            tool_call = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="search_code",
                    arguments=json.dumps(
                        {
                            "query": "GraphCNN",
                        }
                    ),
                ),
            )
            message = SimpleNamespace(content="", tool_calls=[tool_call])
        else:
            message = SimpleNamespace(content="Final answer from tool evidence.")

        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions())


def _settings(use_llm: bool) -> Settings:
    return Settings(
        llm_provider="deepseek",
        deepseek_api_key="test-key",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_chat_model="deepseek-v4-flash",
        embedding_provider="local_hashing",
        reranker_provider="none",
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        vector_store="in_memory",
        vector_db_dir=Path("data/indexes/chroma"),
        vector_collection_name="papercode_documents",
        langsmith_tracing=False,
        langsmith_project="papercode-agent",
        use_llm=use_llm,
    )


def test_deepseek_tool_agent_executes_focused_code_search_tool(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "model.py").write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def forward(self):",
                "        return 'graph pooling'",
            ]
        ),
        encoding="utf-8",
    )

    fake_client = FakeOpenAIClient()
    agent = DeepSeekToolCallingAgent(
        settings=_settings(use_llm=True),
        openai_client=fake_client,
    )

    answer = agent.answer(
        ToolAgentContext(
            question="Where is GraphCNN?",
            project_path=project,
            top_k=1,
        )
    )

    assert answer == "Final answer from tool evidence."

    second_messages = fake_client.chat.completions.calls[1]["messages"]
    tool_messages = [message for message in second_messages if message["role"] == "tool"]

    assert tool_messages
    assert "GraphCNN" in tool_messages[0]["content"]
    assert '"source_type": "code"' in tool_messages[0]["content"]
    assert len(agent.last_tool_calls) == 1
    assert agent.last_tool_calls[0].name == "search_code"
    assert agent.last_tool_calls[0].result_count == 1


def test_deepseek_tool_agent_returns_disabled_message_when_llm_off() -> None:
    agent = DeepSeekToolCallingAgent(settings=_settings(use_llm=False))

    answer = agent.answer(ToolAgentContext(question="Where is GraphCNN?"))

    assert "DeepSeek tool calling is disabled" in answer
