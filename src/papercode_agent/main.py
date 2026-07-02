import argparse
from pathlib import Path

from papercode_agent.ingestion.scanner import ProjectScanner
from papercode_agent.ingestion.paper_parser import PaperParser
from papercode_agent.retrieval.paper_retriever import PaperRetriever
from papercode_agent.retrieval.code_retriever import CodeRetriever
from papercode_agent.generation.answer_generator import AnswerGenerator
from papercode_agent.generation.verifier import AnswerVerifier
from papercode_agent.graph.nodes import run_planning_pipeline
from papercode_agent.graph.builder import build_refining_answer_graph
from papercode_agent.graph.tracing import invoke_graph
from papercode_agent.ingestion.project_loader import (
    build_persistent_project_index,
    build_project_index_summary,
    parse_project_code,
)
from papercode_agent.llm.deepseek_client import ChatMessage, DeepSeekClient
from papercode_agent.llm.deepseek_tool_agent import (
    DeepSeekToolCallingAgent,
    ToolAgentContext,
)
from papercode_agent.tools.retrieval_tools import code_search_tool, paper_search_tool


def main() -> None:
    """Run the PaperCode Agent CLI entry point."""
    parser = argparse.ArgumentParser(prog="papercode-agent")
    subparsers = parser.add_subparsers(dest="command")

    # 扫描命令scan
    scan_parser = subparsers.add_parser("scan", help="Scan a project directory.")
    scan_parser.add_argument("project_path", help="Path to the project directory.")

    # paper命令
    ask_paper_parser = subparsers.add_parser(
        "ask-paper",
        help="Search a paper PDF with a keyword query.",
    )
    ask_paper_parser.add_argument("pdf_path", help="Path to the paper PDF.")
    ask_paper_parser.add_argument("query", help="Search query.")
    ask_paper_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of paper chunks to return.",
    )

    # code命令
    ask_code_parser = subparsers.add_parser(
        "ask-code",
        help="Search source code in a project directory.",
    )
    ask_code_parser.add_argument("project_path", help="Path to the project directory.")
    ask_code_parser.add_argument("query", help="Search query.")
    ask_code_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of code chunks to return.",
    )

    # paper、code结合查询命令
    ask_alignment_parser = subparsers.add_parser(
        "ask-alignment",
        help="Search paper and source code evidence together.",
    )
    ask_alignment_parser.add_argument("pdf_path", help="Path to the paper PDF.")
    ask_alignment_parser.add_argument(
        "project_path", help="Path to the project directory."
    )
    ask_alignment_parser.add_argument("query", help="Search query.")
    ask_alignment_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of paper and code chunks to return.",
    )

    # 分析用户问题，给出执行规划
    plan_parser = subparsers.add_parser(
        "plan",
        help="Classify a question and show the retrieval plan.",
    )
    plan_parser.add_argument("question", help="User question to plan for.")

    # LangGraph执行流
    graph_chat_parser = subparsers.add_parser(
        "graph-chat",
        help="Run the LangGraph paper-code QA workflow.",
    )
    graph_chat_parser.add_argument("pdf_path", help="Path to the paper PDF.")
    graph_chat_parser.add_argument(
        "project_path", help="Path to the project directory."
    )
    graph_chat_parser.add_argument("question", help="User question.")
    graph_chat_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of paper and code evidence chunks to retrieve.",
    )

    llm_test_parser = subparsers.add_parser(
        "llm-test",
        help="Send a manual prompt to the configured DeepSeek client.",
    )
    llm_test_parser.add_argument(
        "prompt",
        nargs="?",
        default="Hello from PaperCode Agent.",
        help="Prompt used to verify the configured LLM client.",
    )

    agent_chat_parser = subparsers.add_parser(
        "agent-chat",
        help="Let DeepSeek decide whether to call retrieval tools.",
    )
    agent_chat_parser.add_argument("pdf_path", help="Path to the paper PDF.")
    agent_chat_parser.add_argument("project_path", help="Path to the project directory.")
    agent_chat_parser.add_argument("question", help="User question.")
    agent_chat_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of evidence chunks to retrieve per source.",
    )
    agent_chat_parser.add_argument(
        "--show-tool-calls",
        action="store_true",
        help="Print local retrieval tools executed after DeepSeek tool calls.",
    )

    index_project_parser = subparsers.add_parser(
        "index-project",
        help="Parse project assets and optionally persist vectors to ChromaDB.",
    )
    index_project_parser.add_argument(
        "project_path",
        nargs="?",
        default=None,
        help="Path to the project directory.",
    )
    index_project_parser.add_argument(
        "--pdf-path",
        default=None,
        help="Optional path to a paper PDF.",
    )
    index_project_parser.add_argument(
        "--persist",
        action="store_true",
        help="Persist vectors to the configured ChromaDB directory.",
    )
    index_project_parser.add_argument(
        "--collection-name",
        default=None,
        help="ChromaDB collection name.",
    )

    args = parser.parse_args()

    if args.command == "scan":
        scan_project(Path(args.project_path))
        return

    if args.command == "ask-paper":
        ask_paper(Path(args.pdf_path), args.query, args.top_k)
        return

    if args.command == "ask-code":
        ask_code(Path(args.project_path), args.query, args.top_k)
        return

    if args.command == "ask-alignment":
        ask_alignment(
            Path(args.pdf_path), Path(args.project_path), args.query, args.top_k
        )
        return

    if args.command == "plan":
        show_plan(args.question)
        return

    if args.command == "graph-chat":
        graph_chat(
            Path(args.pdf_path),
            Path(args.project_path),
            args.question,
            args.top_k,
        )
        return

    if args.command == "llm-test":
        llm_test(args.prompt)
        return

    if args.command == "agent-chat":
        agent_chat(
            Path(args.pdf_path),
            Path(args.project_path),
            args.question,
            args.top_k,
            show_tool_calls=args.show_tool_calls,
        )
        return

    if args.command == "index-project":
        index_project(
            project_path=Path(args.project_path) if args.project_path else None,
            pdf_path=Path(args.pdf_path) if args.pdf_path else None,
            persist=args.persist,
            collection_name=args.collection_name,
        )
        return

    parser.print_help()


def scan_project(project_path: Path) -> None:
    """Scan a project directory and print discovered files."""
    scanner = ProjectScanner()
    files = scanner.scan(project_path)

    for project_file in files:
        relative_path = project_file.path.relative_to(project_path)
        print(f"{project_file.file_type:8} {relative_path}")


def ask_paper(pdf_path: Path, query: str, top_k: int) -> None:
    """Search a paper PDF and print matching chunks."""
    results = paper_search_tool(pdf_path=pdf_path, query=query, top_k=top_k)

    if not results:
        print("No matching paper chunks found.")
        return

    for result in results:
        preview = str(result.get("text", "")).replace("\n", " ")[:500]

        print(f"score: {float(result.get('score', 0.0)):.2f}")
        print(f"paper: {result.get('paper_id', '')}")
        print(f"page: {result.get('page', '')}")
        print(f"chunk: {result.get('chunk_id', result.get('source_id', ''))}")
        print(f"text: {preview}")
        print()


def ask_code(project_path: Path, query: str, top_k: int) -> None:
    """Search source code in a project directory and print matching chunks."""
    results = code_search_tool(project_path=project_path, query=query, top_k=top_k)

    if not results:
        print("No matching code chunks found.")
        return

    for result in results:
        file_path = _display_path(
            Path(str(result.get("file_path", ""))),
            base_path=project_path,
        )
        preview = str(result.get("text", "")).replace("\n", " ")[:500]

        print(f"score: {float(result.get('score', 0.0)):.2f}")
        print(f"file: {file_path}")
        print(f"symbol: {result.get('symbol_name', '')}")
        print(f"type: {result.get('symbol_type', '')}")
        print(f"lines: {result.get('start_line', '')}-{result.get('end_line', '')}")
        print(f"text: {preview}")
        print()


def ask_alignment(pdf_path: Path, project_path: Path, query: str, top_k: int) -> None:
    """Search paper and code evidence for an alignment question."""
    paper_chunks = PaperParser().parse_chunks(pdf_path)
    paper_results = PaperRetriever(paper_chunks).search(query, top_k=top_k)

    code_chunks = parse_project_code(project_path)
    code_results = CodeRetriever(code_chunks).search(query, top_k=top_k)

    answer = AnswerGenerator().generate_alignment_answer(
        query=query,
        paper_results=paper_results,
        code_results=code_results,
    )

    verification = AnswerVerifier().verify_alignment_evidence(
        paper_results=paper_results,
        code_results=code_results,
    )

    print(answer)
    print()
    print("Verification:")
    print(f"is_supported: {verification.is_supported}")
    print(f"missing_evidence: {verification.missing_evidence}")
    print(f"need_more_evidence: {verification.need_more_evidence}")
    print(f"confidence: {verification.confidence:.2f}")


def show_plan(question: str) -> None:
    """Print question classification, plan, and retrieval routes."""
    state = run_planning_pipeline(question)

    print(f"question: {state.get('user_question')}")
    print(f"question_type: {state.get('question_type')}")

    print("plan:")
    for index, step in enumerate(state.get("plan", []), start=1):
        print(f"{index}. {step}")

    routes = state.get("retrieval_routes", [])
    print(f"retrieval_routes: {routes}")


def graph_chat(pdf_path: Path, project_path: Path, question: str, top_k: int) -> None:
    """Run the LangGraph answer workflow and print the final state."""
    graph = build_refining_answer_graph()

    state = invoke_graph(
        graph=graph,
        state={
            "user_question": question,
            "pdf_path": str(pdf_path),
            "project_path": str(project_path),
            "top_k": top_k,
        },
        run_name="papercode.graph_chat",
        metadata={
            "entrypoint": "cli",
            "project_path": str(project_path),
            "pdf_path": str(pdf_path),
        },
    )

    print(f"question_type: {state.get('question_type')}")

    print("plan:")
    for index, step in enumerate(state.get("plan", []), start=1):
        print(f"{index}. {step}")

    print()
    print(state.get("final_answer", ""))

    print()
    print("Verification:")
    verification = state.get("verification_result", {})
    print(f"is_supported: {verification.get('is_supported')}")
    print(f"missing_evidence: {verification.get('missing_evidence')}")
    print(f"need_more_evidence: {verification.get('need_more_evidence')}")
    confidence = verification.get("confidence", 0.0)
    print(f"confidence: {float(confidence):.2f}")
    print(f"search_query: {state.get('search_query')}")
    print(f"retry_count: {state.get('retry_count', 0)}")


def llm_test(prompt: str, client: DeepSeekClient | None = None) -> None:
    """Send one manual prompt to the configured DeepSeek client."""
    llm_client = client or DeepSeekClient()
    response = llm_client.generate(
        [
            ChatMessage(
                role="system",
                content="You are a concise assistant for PaperCode Agent setup tests.",
            ),
            ChatMessage(role="user", content=prompt),
        ]
    )

    print(response)


def agent_chat(
    pdf_path: Path,
    project_path: Path,
    question: str,
    top_k: int,
    show_tool_calls: bool = False,
    agent: DeepSeekToolCallingAgent | None = None,
) -> None:
    """Run DeepSeek tool calling against the retrieval tool."""
    tool_agent = agent or DeepSeekToolCallingAgent()
    answer = tool_agent.answer(
        ToolAgentContext(
            question=question,
            project_path=project_path,
            pdf_path=pdf_path,
            top_k=top_k,
        )
    )

    if show_tool_calls:
        print("Tool calls:")
        tool_calls = getattr(tool_agent, "last_tool_calls", ())

        if not tool_calls:
            print("- none")

        for tool_call in tool_calls:
            print(f"- {tool_call.name}: {tool_call.result_count} result(s)")

        print()

    print(answer)


def index_project(
    project_path: Path | None = None,
    pdf_path: Path | None = None,
    persist: bool = False,
    collection_name: str | None = None,
) -> None:
    """Parse project assets and optionally persist vectors to ChromaDB."""
    if persist:
        summary = build_persistent_project_index(
            project_path=project_path,
            pdf_path=pdf_path,
            collection_name=collection_name,
        )
    else:
        summary = build_project_index_summary(
            project_path=project_path,
            pdf_path=pdf_path,
        )

    print(f"total_files: {summary.total_files}")
    print(f"file_type_counts: {summary.file_type_counts}")
    print(f"paper_chunks: {summary.paper_chunks}")
    print(f"code_chunks: {summary.code_chunks}")
    print(f"doc_chunks: {summary.doc_chunks}")
    print(f"log_chunks: {summary.log_chunks}")
    print(f"indexed_sources: {len(summary.indexed_sources)}")
    print(f"persisted_vectors: {summary.persisted_vectors}")
    print(f"manifest_path: {summary.manifest_path}")


def _display_path(path: Path, base_path: Path) -> Path:
    try:
        return path.relative_to(base_path)
    except ValueError:
        return path


if __name__ == "__main__":
    main()
