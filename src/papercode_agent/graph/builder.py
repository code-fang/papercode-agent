from langgraph.graph import START, END, StateGraph

from papercode_agent.graph.nodes import (
    classify_question,
    make_plan,
    no_retrieval_placeholder,
    retrieve_code,
    retrieve_code_placeholder,
    retrieve_mixed,
    retrieve_mixed_placeholder,
    retrieve_paper,
    retrieve_paper_placeholder,
    route_retrieval,
    select_retrieval_node,
    generate_answer,
    verify_answer,
    merge_evidence,
    refine_query,
    should_refine_or_end,
)

from papercode_agent.graph.state import AgentState


def build_planning_graph():
    """Build the planning-only LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("classify_question", classify_question)
    graph.add_node("make_plan", make_plan)
    graph.add_node("route_retrieval", route_retrieval)

    graph.add_edge(START, "classify_question")
    graph.add_edge("classify_question", "make_plan")
    graph.add_edge("make_plan", "route_retrieval")
    graph.add_edge("route_retrieval", END)

    return graph.compile()


def build_routed_planning_graph():
    """Build a planning graph with conditional retrieval routing."""
    graph = StateGraph(AgentState)

    graph.add_node("classify_question", classify_question)
    graph.add_node("make_plan", make_plan)
    graph.add_node("retrieve_paper", retrieve_paper_placeholder)
    graph.add_node("retrieve_code", retrieve_code_placeholder)
    graph.add_node("retrieve_mixed", retrieve_mixed_placeholder)
    graph.add_node("no_retrieval", no_retrieval_placeholder)

    graph.add_edge(START, "classify_question")
    graph.add_edge("classify_question", "make_plan")

    graph.add_conditional_edges(
        "make_plan",
        select_retrieval_node,
        {
            "retrieve_paper": "retrieve_paper",
            "retrieve_code": "retrieve_code",
            "retrieve_mixed": "retrieve_mixed",
            "no_retrieval": "no_retrieval",
        },
    )

    graph.add_edge("retrieve_paper", END)
    graph.add_edge("retrieve_code", END)
    graph.add_edge("retrieve_mixed", END)
    graph.add_edge("no_retrieval", END)

    return graph.compile()


def build_retrieval_graph():
    """Build a LangGraph workflow with real paper/code retrieval nodes."""
    graph = StateGraph(AgentState)

    graph.add_node("classify_question", classify_question)
    graph.add_node("make_plan", make_plan)
    graph.add_node("retrieve_paper", retrieve_paper)
    graph.add_node("retrieve_code", retrieve_code)
    graph.add_node("retrieve_mixed", retrieve_mixed)
    graph.add_node("no_retrieval", no_retrieval_placeholder)

    graph.add_edge(START, "classify_question")
    graph.add_edge("classify_question", "make_plan")

    graph.add_conditional_edges(
        "make_plan",
        select_retrieval_node,
        {
            "retrieve_paper": "retrieve_paper",
            "retrieve_code": "retrieve_code",
            "retrieve_mixed": "retrieve_mixed",
            "no_retrieval": "no_retrieval",
        },
    )

    graph.add_edge("retrieve_paper", END)
    graph.add_edge("retrieve_code", END)
    graph.add_edge("retrieve_mixed", END)
    graph.add_edge("no_retrieval", END)

    return graph.compile()


def build_answer_graph():
    """Build a LangGraph workflow from planning to retrieval, answer, and verification."""
    graph = StateGraph(AgentState)

    graph.add_node("classify_question", classify_question)
    graph.add_node("make_plan", make_plan)
    graph.add_node("retrieve_paper", retrieve_paper)
    graph.add_node("retrieve_code", retrieve_code)
    graph.add_node("retrieve_mixed", retrieve_mixed)
    graph.add_node("no_retrieval", no_retrieval_placeholder)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("verify_answer", verify_answer)
    graph.add_node("merge_evidence", merge_evidence)

    graph.add_edge(START, "classify_question")
    graph.add_edge("classify_question", "make_plan")

    graph.add_conditional_edges(
        "make_plan",
        select_retrieval_node,
        {
            "retrieve_paper": "retrieve_paper",
            "retrieve_code": "retrieve_code",
            "retrieve_mixed": "retrieve_mixed",
            "no_retrieval": "no_retrieval",
        },
    )

    graph.add_edge("retrieve_paper", "merge_evidence")
    graph.add_edge("retrieve_code", "merge_evidence")
    graph.add_edge("retrieve_mixed", "merge_evidence")
    graph.add_edge("no_retrieval", "merge_evidence")

    graph.add_edge("merge_evidence", "generate_answer")
    graph.add_edge("generate_answer", "verify_answer")
    graph.add_edge("verify_answer", END)

    return graph.compile()


def build_refining_answer_graph():
    """Build an answer graph with query refinement loop."""
    graph = StateGraph(AgentState)

    graph.add_node("classify_question", classify_question)
    graph.add_node("make_plan", make_plan)
    graph.add_node("retrieve_paper", retrieve_paper)
    graph.add_node("retrieve_code", retrieve_code)
    graph.add_node("retrieve_mixed", retrieve_mixed)
    graph.add_node("no_retrieval", no_retrieval_placeholder)
    graph.add_node("merge_evidence", merge_evidence)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("verify_answer", verify_answer)
    graph.add_node("refine_query", refine_query)

    graph.add_edge(START, "classify_question")
    graph.add_edge("classify_question", "make_plan")

    graph.add_conditional_edges(
        "make_plan",
        select_retrieval_node,
        {
            "retrieve_paper": "retrieve_paper",
            "retrieve_code": "retrieve_code",
            "retrieve_mixed": "retrieve_mixed",
            "no_retrieval": "no_retrieval",
        },
    )

    graph.add_edge("retrieve_paper", "merge_evidence")
    graph.add_edge("retrieve_code", "merge_evidence")
    graph.add_edge("retrieve_mixed", "merge_evidence")
    graph.add_edge("no_retrieval", "merge_evidence")
    graph.add_edge("merge_evidence", "generate_answer")
    graph.add_edge("generate_answer", "verify_answer")

    graph.add_conditional_edges(
        "verify_answer",
        should_refine_or_end,
        {
            "refine_query": "refine_query",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "refine_query",
        select_retrieval_node,
        {
            "retrieve_paper": "retrieve_paper",
            "retrieve_code": "retrieve_code",
            "retrieve_mixed": "retrieve_mixed",
            "no_retrieval": "no_retrieval",
        },
    )

    return graph.compile()
