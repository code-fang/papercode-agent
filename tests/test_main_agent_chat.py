from pathlib import Path

from papercode_agent.llm.deepseek_tool_agent import ExecutedToolCall, ToolAgentContext
from papercode_agent.main import agent_chat


class FakeToolAgent:
    def __init__(self) -> None:
        self.context: ToolAgentContext | None = None
        self.last_tool_calls = (
            ExecutedToolCall(
                name="search_code",
                arguments={"query": "GraphCNN"},
                result_count=1,
            ),
        )

    def answer(self, context: ToolAgentContext) -> str:
        self.context = context
        return "agent answer"


def test_agent_chat_prints_tool_agent_answer(capsys, tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    project_path = tmp_path / "project"
    agent = FakeToolAgent()

    agent_chat(
        pdf_path=pdf_path,
        project_path=project_path,
        question="GraphCNN 在哪里？",
        top_k=2,
        agent=agent,
    )

    captured = capsys.readouterr()

    assert "agent answer" in captured.out
    assert agent.context is not None
    assert agent.context.pdf_path == pdf_path
    assert agent.context.project_path == project_path
    assert agent.context.top_k == 2


def test_agent_chat_can_print_tool_calls(capsys, tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    project_path = tmp_path / "project"
    agent = FakeToolAgent()

    agent_chat(
        pdf_path=pdf_path,
        project_path=project_path,
        question="Where is GraphCNN?",
        top_k=2,
        show_tool_calls=True,
        agent=agent,
    )

    captured = capsys.readouterr()

    assert "Tool calls:" in captured.out
    assert "- search_code: 1 result(s)" in captured.out
    assert "agent answer" in captured.out
