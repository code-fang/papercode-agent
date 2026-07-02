from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from papercode_agent.tools.langgraph_retrieval_tools import (
    code_search_langgraph_tool,
    doc_search_langgraph_tool,
    hybrid_search_langgraph_tool,
    log_search_langgraph_tool,
    paper_search_langgraph_tool,
)


class RetrievalToolState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    project_path: str
    pdf_path: str
    top_k: int
    final_answer: str


def request_hybrid_search(state: RetrievalToolState) -> dict[str, list[AIMessage]]:
    """Create a tool call request for ToolNode."""
    tool_call = {
        "name": "hybrid_search_langgraph_tool",
        "args": {
            "query": state["query"],
            "project_path": state.get("project_path", ""),
            "pdf_path": state.get("pdf_path", ""),
            "top_k": state.get("top_k", 3),
        },
        "id": "hybrid_search_call_1",
        "type": "tool_call",
    }

    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[tool_call],
            )
        ]
    }


def request_code_search(state: RetrievalToolState) -> dict[str, list[AIMessage]]:
    """Create a focused source-code search tool call request."""
    tool_call = {
        "name": "code_search_langgraph_tool",
        "args": {
            "query": state["query"],
            "project_path": state.get("project_path", ""),
            "top_k": state.get("top_k", 3),
        },
        "id": "code_search_call_1",
        "type": "tool_call",
    }

    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[tool_call],
            )
        ]
    }


def build_retrieval_tool_graph():
    """Build a minimal LangGraph ToolNode workflow."""
    graph = StateGraph(RetrievalToolState)

    graph.add_node("request_hybrid_search", request_hybrid_search)
    graph.add_node("tools", ToolNode([hybrid_search_langgraph_tool]))

    graph.add_edge(START, "request_hybrid_search")
    graph.add_edge("request_hybrid_search", "tools")
    graph.add_edge("tools", END)

    return graph.compile()


def build_focused_retrieval_tool_graph():
    """Build a ToolNode workflow with focused retrieval tools."""
    graph = StateGraph(RetrievalToolState)

    graph.add_node("request_code_search", request_code_search)
    graph.add_node(
        "tools",
        ToolNode(
            [
                paper_search_langgraph_tool,
                code_search_langgraph_tool,
                doc_search_langgraph_tool,
                log_search_langgraph_tool,
            ]
        ),
    )

    graph.add_edge(START, "request_code_search")
    graph.add_edge("request_code_search", "tools")
    graph.add_edge("tools", END)

    return graph.compile()


def fake_llm_request_tool(state: RetrievalToolState) -> dict[str, list[AIMessage]]:
    """Simulate an LLM deciding to call the hybrid search tool."""
    return request_hybrid_search(state)


def fake_llm_answer_from_tool(state: RetrievalToolState) -> dict[str, object]:
    """Simulate an LLM answering after observing tool results."""
    tool_messages = [
        message for message in state["messages"] if isinstance(message, ToolMessage)
    ]
    tool_content = tool_messages[-1].content if tool_messages else "[]"
    final_answer = f"工具调用完成，检索结果如下：\n{tool_content}"

    return {
        "messages": [AIMessage(content=final_answer)],
        "final_answer": final_answer,
    }


def build_fake_tool_call_agent_graph():
    """Build a fake LLM -> ToolNode -> fake answer graph for learning."""
    graph = StateGraph(RetrievalToolState)

    graph.add_node("agent", fake_llm_request_tool)
    graph.add_node("tools", ToolNode([hybrid_search_langgraph_tool]))
    graph.add_node("answer", fake_llm_answer_from_tool)

    graph.add_edge(START, "agent")
    graph.add_edge("agent", "tools")
    graph.add_edge("tools", "answer")
    graph.add_edge("answer", END)

    return graph.compile()
