from pathlib import Path

from langchain_core.messages import ToolMessage

from papercode_agent.graph.tool_builder import (
    build_fake_tool_call_agent_graph,
    build_focused_retrieval_tool_graph,
    build_retrieval_tool_graph,
)


def test_retrieval_tool_graph_executes_tool_node(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    source = project / "model.py"
    source.write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def forward(self):",
                "        return 'graph pooling'",
            ]
        ),
        encoding="utf-8",
    )

    graph = build_retrieval_tool_graph()

    state = graph.invoke(
        {
            "messages": [],
            "query": "GraphCNN",
            "project_path": str(project),
            "pdf_path": "",
            "top_k": 1,
        }
    )

    tool_messages = [
        message for message in state["messages"] if isinstance(message, ToolMessage)
    ]

    assert tool_messages
    assert "GraphCNN" in tool_messages[0].content
    assert '"source_type": "code"' in tool_messages[0].content


def test_fake_tool_call_agent_graph_returns_final_answer(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    source = project / "model.py"
    source.write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def forward(self):",
                "        return 'graph pooling'",
            ]
        ),
        encoding="utf-8",
    )

    graph = build_fake_tool_call_agent_graph()

    state = graph.invoke(
        {
            "messages": [],
            "query": "GraphCNN",
            "project_path": str(project),
            "pdf_path": "",
            "top_k": 1,
        }
    )

    assert "工具调用完成" in state["final_answer"]
    assert "GraphCNN" in state["final_answer"]


def test_focused_retrieval_tool_graph_executes_code_tool(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    source = project / "model.py"
    source.write_text(
        "\n".join(
            [
                "class GraphCNN:",
                "    def forward(self):",
                "        return 'graph pooling'",
            ]
        ),
        encoding="utf-8",
    )

    graph = build_focused_retrieval_tool_graph()

    state = graph.invoke(
        {
            "messages": [],
            "query": "GraphCNN",
            "project_path": str(project),
            "pdf_path": "",
            "top_k": 1,
        }
    )

    tool_messages = [
        message for message in state["messages"] if isinstance(message, ToolMessage)
    ]

    assert tool_messages
    assert "GraphCNN" in tool_messages[0].content
    assert '"source_type": "code"' in tool_messages[0].content
