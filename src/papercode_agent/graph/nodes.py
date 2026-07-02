from pathlib import Path
from dataclasses import replace

from papercode_agent.graph.state import AgentState, Evidence, QuestionType
from papercode_agent.config import load_settings

from papercode_agent.ingestion.paper_parser import PaperChunk
from papercode_agent.ingestion.code_parser import CodeChunk
from papercode_agent.ingestion.doc_parser import DocChunk
from papercode_agent.ingestion.log_parser import LogChunk

from papercode_agent.generation.answer_generator import AnswerGenerator
from papercode_agent.generation.llm_answer_generator import LLMAnswerGenerator
from papercode_agent.generation.verifier import AnswerVerifier
from papercode_agent.llm.deepseek_client import DeepSeekClient

from papercode_agent.retrieval.code_retriever import CodeSearchResult
from papercode_agent.retrieval.paper_retriever import PaperSearchResult
from papercode_agent.retrieval.doc_retriever import DocSearchResult
from papercode_agent.retrieval.log_retriever import LogSearchResult

from papercode_agent.tools.retrieval_tools import (
    code_search_tool,
    doc_search_tool,
    hybrid_search_tool,
    log_search_tool,
    paper_search_tool,
)


def _paper_results_from_evidence(
    evidence: list[Evidence],
) -> list[PaperSearchResult]:
    results: list[PaperSearchResult] = []

    for item in evidence:
        chunk = PaperChunk(
            paper_id=str(item.get("paper_id", "")),
            page=int(item.get("page", 0)),
            chunk_id=str(item.get("chunk_id", "")),
            text=str(item.get("text", "")),
        )
        results.append(
            PaperSearchResult(
                chunk=chunk,
                score=float(item.get("score", 0.0)),
            )
        )

    return results


def _code_results_from_evidence(
    evidence: list[Evidence],
) -> list[CodeSearchResult]:
    results: list[CodeSearchResult] = []

    for item in evidence:
        chunk = CodeChunk(
            file_path=Path(str(item.get("file_path", ""))),
            language=str(item.get("language", "python")),
            symbol_name=str(item.get("symbol_name", "")),
            symbol_type=str(item.get("symbol_type", "")),
            start_line=int(item.get("start_line", 0)),
            end_line=int(item.get("end_line", 0)),
            text=str(item.get("text", "")),
        )
        results.append(
            CodeSearchResult(
                chunk=chunk,
                score=float(item.get("score", 0.0)),
            )
        )

    return results


def classify_question_text(question: str) -> QuestionType:
    """Classify a user question with simple keyword rules."""
    normalized = question.lower()

    alignment_terms = [
        "代码哪里",
        "源码哪里",
        "哪里实现",
        "对应",
        "对齐",
        "implementation",
        "implemented",
        "source code",
        "in code",
    ]
    paper_terms = [
        "论文",
        "paper",
        "贡献",
        "核心设计",
        "解决了什么",
        "abstract",
        "method",
    ]
    code_terms = [
        "函数",
        "类",
        "模块",
        "代码",
        "源码",
        "file",
        "function",
        "class",
        "GraphCNN".lower(),
    ]
    experiment_terms = [
        "实验",
        "复现",
        "运行",
        "脚本",
        "参数",
        "dataset",
        "train",
        "accuracy",
        "result",
    ]
    overview_terms = [
        "项目整体",
        "阅读路线",
        "项目结构",
        "overview",
        "summary",
        "readme",
    ]
    debug_terms = [
        "报错",
        "错误",
        "失败",
        "bug",
        "exception",
        "traceback",
        "error",
    ]
    system_terms = [
        "你是谁",
        "你是什么",
        "你能做什么",
        "介绍一下自己",
        "你的能力",
        "who are you",
        "what are you",
        "what can you do",
    ]
    chitchat_terms = [
        "你好",
        "您好",
        "hello",
        "hi",
        "谢谢",
        "thanks",
        "thank you",
        "早上好",
        "晚上好",
    ]

    has_paper = _contains_any(normalized, paper_terms)
    has_code = _contains_any(normalized, code_terms)
    has_alignment = _contains_any(normalized, alignment_terms)

    if _contains_any(normalized, system_terms):
        return "system_question"

    if _contains_any(normalized, chitchat_terms):
        return "chitchat_question"

    if _contains_any(normalized, debug_terms):
        return "debug_question"

    if has_alignment or (has_paper and has_code):
        return "paper_code_alignment"

    if _contains_any(normalized, experiment_terms):
        return "experiment_question"

    if _contains_any(normalized, overview_terms):
        return "project_overview"

    if has_paper:
        return "paper_question"

    if has_code:
        return "code_question"

    return "unknown"


def classify_question(state: AgentState) -> AgentState:
    """Classify the question inside an agent state."""
    question = state.get("user_question", "")
    question_type = classify_question_text(question)

    return {
        **state,
        "question_type": question_type,
    }


def _contains_any(text: str, terms: list[str]) -> bool:
    return any(term.lower() in text for term in terms)


def make_plan(state: AgentState) -> AgentState:
    """Create a retrieval plan for the classified question."""
    question_type = state.get("question_type", "unknown")

    plan_by_type = {
        "paper_question": [
            "检索论文 PDF 中与用户问题相关的段落。",
            "保留 paper_id、page、chunk_id 和文本证据。",
            "只基于论文证据生成回答。",
        ],
        "code_question": [
            "扫描并解析项目源码文件。",
            "检索相关函数、类或模块。",
            "保留 file_path、symbol_name 和行号证据。",
        ],
        "paper_code_alignment": [
            "先检索论文中相关设计、术语或方法描述。",
            "根据论文术语检索源码中的函数、类或模块。",
            "合并论文证据和代码证据，生成设计到实现的候选映射。",
        ],
        "experiment_question": [
            "检索 README、脚本、日志和结果文件。",
            "定位实验入口、参数和输出结果。",
            "基于脚本与日志证据回答复现实验相关问题。",
        ],
        "project_overview": [
            "扫描项目文件结构。",
            "检索 README、论文摘要和核心源码文件。",
            "生成项目阅读路线和模块概览。",
        ],
        "debug_question": [
            "检索错误信息、日志和相关源码。",
            "定位可能出错的模块或函数。",
            "输出基于证据的排查建议。",
        ],
        "system_question": [
            "识别为系统身份或能力说明问题。",
            "不执行 RAG 检索。",
            "直接说明 PaperCode Agent 的定位、能力和适合的问题类型。",
        ],
        "chitchat_question": [
            "识别为闲聊或问候。",
            "不执行 RAG 检索。",
            "给出简短回应，并引导用户提出论文、代码或实验相关问题。",
        ],
        "unknown": [
            "问题类型不明确。",
            "建议用户补充论文概念、函数名、模块名或实验信息。",
        ],
    }

    return {
        **state,
        "plan": plan_by_type.get(question_type, plan_by_type["unknown"]),
    }


def route_retrieval(state: AgentState) -> AgentState:
    """Choose retrieval routes from the classified question type."""
    question_type = state.get("question_type", "unknown")

    routes_by_type = {
        "paper_question": ["paper"],
        "code_question": ["code"],
        "paper_code_alignment": ["paper", "code", "doc"],
        "experiment_question": ["log", "doc"],
        "project_overview": ["doc", "paper", "code"],
        "debug_question": ["code", "log"],
        "system_question": [],
        "chitchat_question": [],
        "unknown": [],
    }

    return {
        **state,
        "retrieval_routes": routes_by_type.get(question_type, []),
    }


def run_planning_pipeline(question: str) -> AgentState:
    """Run question classification, planning, and retrieval routing."""
    state: AgentState = {"user_question": question}

    state = classify_question(state)
    state = make_plan(state)
    state = route_retrieval(state)

    return state


def select_retrieval_node(state: AgentState) -> str:
    """Select the next retrieval node for LangGraph conditional routing."""
    question_type = state.get("question_type", "unknown")
    if question_type == "paper_question":
        return "retrieve_paper"

    if question_type == "code_question":
        return "retrieve_code"

    if question_type in {
        "paper_code_alignment",
        "project_overview",
        "experiment_question",
        "debug_question",
    }:
        return "retrieve_mixed"

    return "no_retrieval"


def retrieve_paper_placeholder(state: AgentState) -> AgentState:
    """Placeholder paper retrieval node."""
    return {
        **state,
        "selected_retriever": "paper",
        "paper_evidence": [
            {
                "source_type": "paper",
                "text": "placeholder paper evidence",
                "score": 1.0,
            }
        ],
    }


def retrieve_code_placeholder(state: AgentState) -> AgentState:
    """Placeholder code retrieval node."""
    return {
        **state,
        "selected_retriever": "code",
        "code_evidence": [
            {
                "source_type": "code",
                "text": "placeholder code evidence",
                "score": 1.0,
            }
        ],
    }


def retrieve_mixed_placeholder(state: AgentState) -> AgentState:
    """Placeholder mixed retrieval node."""
    return {
        **state,
        "selected_retriever": "mixed",
        "paper_evidence": [
            {
                "source_type": "paper",
                "text": "placeholder paper evidence",
                "score": 1.0,
            }
        ],
        "code_evidence": [
            {
                "source_type": "code",
                "text": "placeholder code evidence",
                "score": 1.0,
            }
        ],
    }


def no_retrieval_placeholder(state: AgentState) -> AgentState:
    """Placeholder node used when no retrieval route is available."""
    return {
        **state,
        "selected_retriever": "none",
        "paper_evidence": [],
        "code_evidence": [],
        "doc_evidence": [],
        "log_evidence": [],
    }


def _get_top_k(state: AgentState) -> int:
    return int(state.get("top_k", 3))


def retrieve_paper(state: AgentState) -> AgentState:
    """Retrieve paper evidence from a PDF path in state."""
    pdf_path_text = state.get("pdf_path")
    if not pdf_path_text:
        return {
            **state,
            "selected_retriever": "paper",
            "paper_evidence": [],
        }

    paper_evidence = paper_search_tool(
        pdf_path=Path(pdf_path_text),
        query=_get_search_query(state),
        top_k=_get_top_k(state),
    )

    return {
        **state,
        "selected_retriever": "paper",
        "paper_evidence": paper_evidence,
    }


def retrieve_code(state: AgentState) -> AgentState:
    """Retrieve code evidence from a project path in state."""
    project_path_text = state.get("project_path")
    if not project_path_text:
        return {
            **state,
            "selected_retriever": "code",
            "code_evidence": [],
        }

    code_evidence = code_search_tool(
        project_path=Path(project_path_text),
        query=_get_search_query(state),
        top_k=_get_top_k(state),
    )

    return {
        **state,
        "selected_retriever": "code",
        "code_evidence": code_evidence,
    }


def retrieve_docs(state: AgentState) -> AgentState:
    """Retrieve project documentation evidence from a project path in state."""
    project_path_text = state.get("project_path")
    if not project_path_text:
        return {
            **state,
            "doc_evidence": [],
        }

    doc_evidence = doc_search_tool(
        project_path=Path(project_path_text),
        query=_get_search_query(state),
        top_k=_get_top_k(state),
    )

    return {
        **state,
        "doc_evidence": doc_evidence,
    }


def retrieve_logs(state: AgentState) -> AgentState:
    """Retrieve experiment, script, result, and log evidence."""
    project_path_text = state.get("project_path")
    if not project_path_text:
        return {
            **state,
            "log_evidence": [],
        }

    log_evidence = log_search_tool(
        project_path=Path(project_path_text),
        query=_get_search_query(state),
        top_k=_get_top_k(state),
    )

    return {
        **state,
        "log_evidence": log_evidence,
    }


def retrieve_mixed(state: AgentState) -> AgentState:
    """Retrieve paper, code, documentation, and log evidence through tools."""
    project_path_text = state.get("project_path")
    pdf_path_text = state.get("pdf_path")

    evidence = hybrid_search_tool(
        query=_get_search_query(state),
        project_path=Path(project_path_text) if project_path_text else None,
        pdf_path=Path(pdf_path_text) if pdf_path_text else None,
        top_k=_get_top_k(state),
        source_types=["paper", "code", "doc", "log"],
    )
    evidence_by_source = _group_evidence_by_source(evidence)

    return {
        **state,
        "selected_retriever": "mixed",
        "paper_evidence": evidence_by_source["paper"],
        "code_evidence": evidence_by_source["code"],
        "doc_evidence": evidence_by_source["doc"],
        "log_evidence": evidence_by_source["log"],
    }


def generate_answer(state: AgentState) -> AgentState:
    """Generate a structured answer from merged evidence."""
    merged_evidence = state.get("merged_evidence", [])
    paper_evidence, code_evidence, doc_evidence, log_evidence = _split_merged_evidence(
        merged_evidence
    )

    paper_results = _paper_results_from_evidence(paper_evidence)
    code_results = _code_results_from_evidence(code_evidence)
    doc_results = _doc_results_from_evidence(doc_evidence)
    log_results = _log_results_from_evidence(log_evidence)

    question_type = state.get("question_type", "unknown")
    generator = _build_answer_generator(state)

    if question_type == "paper_question":
        answer = generator.generate_paper_answer(
            query=state.get("user_question", ""),
            paper_results=paper_results,
        )
    elif question_type == "code_question":
        answer = generator.generate_code_answer(
            query=state.get("user_question", ""),
            code_results=code_results,
        )
    elif question_type == "project_overview":
        answer = generator.generate_doc_answer(
            query=state.get("user_question", ""),
            doc_results=doc_results,
        )
    elif question_type == "experiment_question":
        answer = generator.generate_experiment_answer(
            query=state.get("user_question", ""),
            doc_results=doc_results,
            log_results=log_results,
        )
    elif question_type == "debug_question":
        answer = generator.generate_debug_answer(
            query=state.get("user_question", ""),
            code_results=code_results,
            log_results=log_results,
        )
    elif question_type == "system_question":
        answer = generator.generate_system_answer(
            query=state.get("user_question", ""),
        )
    elif question_type == "chitchat_question":
        answer = generator.generate_chitchat_answer(
            query=state.get("user_question", ""),
        )
    else:
        answer = generator.generate_alignment_answer(
            query=state.get("user_question", ""),
            paper_results=paper_results,
            code_results=code_results,
            doc_results=doc_results,
        )

    return {
        **state,
        "final_answer": answer,
    }


def verify_answer(state: AgentState) -> AgentState:
    """Verify whether the generated answer has enough evidence."""
    merged_evidence = state.get("merged_evidence", [])
    paper_evidence, code_evidence, doc_evidence, log_evidence = _split_merged_evidence(
        merged_evidence
    )

    paper_results = _paper_results_from_evidence(paper_evidence)
    code_results = _code_results_from_evidence(code_evidence)
    doc_results = _doc_results_from_evidence(doc_evidence)
    log_results = _log_results_from_evidence(log_evidence)
    verifier = AnswerVerifier()
    question_type = state.get("question_type", "unknown")

    if question_type == "paper_question":
        verification = verifier.verify_paper_evidence(paper_results)
    elif question_type == "code_question":
        verification = verifier.verify_code_evidence(code_results)
    elif question_type == "project_overview":
        verification = verifier.verify_doc_evidence(doc_results)
    elif question_type == "experiment_question":
        verification = verifier.verify_experiment_evidence(doc_results, log_results)
    elif question_type == "debug_question":
        verification = verifier.verify_debug_evidence(code_results, log_results)
    elif question_type in {"system_question", "chitchat_question"}:
        return {
            **state,
            "verification_result": {
                "is_supported": True,
                "missing_evidence": [],
                "need_more_evidence": False,
                "confidence": 1.0,
            },
        }
    else:
        verification = verifier.verify_alignment_evidence(
            paper_results=paper_results,
            code_results=code_results,
        )

    return {
        **state,
        "verification_result": {
            "is_supported": verification.is_supported,
            "missing_evidence": verification.missing_evidence,
            "need_more_evidence": verification.need_more_evidence,
            "confidence": verification.confidence,
        },
    }


def merge_evidence(state: AgentState) -> AgentState:
    """Merge evidence from all retrieval sources and remove duplicates."""
    evidence_items: list[Evidence] = []

    evidence_items.extend(state.get("paper_evidence", []))
    evidence_items.extend(state.get("code_evidence", []))
    evidence_items.extend(state.get("doc_evidence", []))
    evidence_items.extend(state.get("log_evidence", []))

    merged: list[Evidence] = []
    seen_keys: set[tuple[object, ...]] = set()

    for item in evidence_items:
        key = (
            item.get("source_type"),
            item.get("paper_id"),
            item.get("chunk_id"),
            item.get("file_path"),
            item.get("symbol_name"),
            item.get("start_line"),
            item.get("end_line"),
        )

        if key in seen_keys:
            continue

        seen_keys.add(key)
        merged.append(item)

    merged.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)

    return {
        **state,
        "merged_evidence": merged,
    }


def _split_merged_evidence(
    evidence: list[Evidence],
) -> tuple[list[Evidence], list[Evidence], list[Evidence], list[Evidence]]:
    paper_evidence = [item for item in evidence if item.get("source_type") == "paper"]
    code_evidence = [item for item in evidence if item.get("source_type") == "code"]
    doc_evidence = [item for item in evidence if item.get("source_type") == "doc"]
    log_evidence = [item for item in evidence if item.get("source_type") == "log"]

    return paper_evidence, code_evidence, doc_evidence, log_evidence


def _doc_results_from_evidence(
    evidence: list[Evidence],
) -> list[DocSearchResult]:
    results: list[DocSearchResult] = []

    for item in evidence:
        chunk = DocChunk(
            file_path=Path(str(item.get("file_path", ""))),
            section=str(item.get("section", "")),
            text=str(item.get("text", "")),
        )
        results.append(
            DocSearchResult(
                chunk=chunk,
                score=float(item.get("score", 0.0)),
            )
        )

    return results


def _log_results_from_evidence(
    evidence: list[Evidence],
) -> list[LogSearchResult]:
    results: list[LogSearchResult] = []

    for item in evidence:
        chunk = LogChunk(
            file_path=Path(str(item.get("file_path", ""))),
            line_start=int(item.get("line_start", 0)),
            line_end=int(item.get("line_end", 0)),
            text=str(item.get("text", "")),
        )
        results.append(
            LogSearchResult(
                chunk=chunk,
                score=float(item.get("score", 0.0)),
            )
        )

    return results


def _get_search_query(state: AgentState) -> str:
    return state.get("search_query") or state.get("user_question", "")


def _build_answer_generator(state: AgentState) -> AnswerGenerator | LLMAnswerGenerator:
    settings = load_settings()

    if "use_llm" in state:
        settings = replace(settings, use_llm=bool(state["use_llm"]))

    if settings.use_llm:
        return LLMAnswerGenerator(llm_client=DeepSeekClient(settings=settings))

    return AnswerGenerator()


def _group_evidence_by_source(
    evidence_items: list[Evidence],
) -> dict[str, list[Evidence]]:
    evidence_by_source: dict[str, list[Evidence]] = {
        "paper": [],
        "code": [],
        "doc": [],
        "log": [],
    }

    for evidence in evidence_items:
        source_type = str(evidence.get("source_type", ""))

        if source_type in evidence_by_source:
            evidence_by_source[source_type].append(evidence)

    return evidence_by_source


def refine_query(state: AgentState) -> AgentState:
    """Refine the search query when evidence is insufficient."""
    retry_count = int(state.get("retry_count", 0)) + 1
    query = state.get("search_query") or state.get("user_question", "")

    refined_query = _refine_query_text(query)

    return {
        **state,
        "search_query": refined_query,
        "retry_count": retry_count,
    }


def _refine_query_text(query: str) -> str:
    refined = query

    fillers = [
        "论文中的",
        "论文中",
        "在代码哪里实现",
        "源码哪里实现",
        "代码哪里实现",
        "在哪里实现",
        "哪里实现",
        "在哪里",
        "哪里",
        "实现",
        "？",
        "?",
    ]

    for filler in fillers:
        refined = refined.replace(filler, " ")

    refined = " ".join(refined.split())
    return refined or query


def should_refine_or_end(state: AgentState) -> str:
    """Decide whether to refine the query or finish."""
    verification = state.get("verification_result", {})
    need_more_evidence = bool(verification.get("need_more_evidence", False))
    retry_count = int(state.get("retry_count", 0))

    if need_more_evidence and retry_count < 2:
        return "refine_query"

    return "end"
