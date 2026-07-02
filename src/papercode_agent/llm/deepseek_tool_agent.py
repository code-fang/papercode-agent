from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from openai import OpenAI

from papercode_agent.config import Settings, load_settings
from papercode_agent.graph.state import Evidence
from papercode_agent.tools.retrieval_tools import (
    code_search_tool,
    doc_search_tool,
    log_search_tool,
    paper_search_tool,
)


def _query_property(description: str) -> dict[str, str]:
    return {
        "type": "string",
        "description": description,
    }


def _path_property(description: str) -> dict[str, str]:
    return {
        "type": "string",
        "description": description,
    }


def _top_k_property() -> dict[str, str]:
    return {
        "type": "integer",
        "description": "Number of evidence items to retrieve.",
    }


def _tool_spec(
    name: str,
    description: str,
    properties: dict[str, dict[str, str]],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": ["query"],
            },
        },
    }


PAPER_SEARCH_TOOL_SPEC = _tool_spec(
    name="search_paper",
    description=(
        "Search the paper PDF for theoretical claims, methods, definitions, "
        "figures, equations, and paper-side evidence."
    ),
    properties={
        "query": _query_property("The paper search query."),
        "pdf_path": _path_property("Optional local paper PDF path."),
        "top_k": _top_k_property(),
    },
)

CODE_SEARCH_TOOL_SPEC = _tool_spec(
    name="search_code",
    description=(
        "Search source code for classes, functions, modules, implementation "
        "details, and code-side evidence."
    ),
    properties={
        "query": _query_property("The source-code search query."),
        "project_path": _path_property("Optional local project directory path."),
        "top_k": _top_k_property(),
    },
)

DOC_SEARCH_TOOL_SPEC = _tool_spec(
    name="search_docs",
    description=(
        "Search project documentation such as README, requirements, license, "
        "configuration notes, and usage instructions."
    ),
    properties={
        "query": _query_property("The project-documentation search query."),
        "project_path": _path_property("Optional local project directory path."),
        "top_k": _top_k_property(),
    },
)

LOG_SEARCH_TOOL_SPEC = _tool_spec(
    name="search_logs",
    description=(
        "Search logs, scripts, command files, CSV results, and experiment "
        "artifacts for run/debug/metric evidence."
    ),
    properties={
        "query": _query_property("The log, script, or experiment search query."),
        "project_path": _path_property("Optional local project directory path."),
        "top_k": _top_k_property(),
    },
)

RETRIEVAL_TOOL_SPECS = [
    PAPER_SEARCH_TOOL_SPEC,
    CODE_SEARCH_TOOL_SPEC,
    DOC_SEARCH_TOOL_SPEC,
    LOG_SEARCH_TOOL_SPEC,
]


@dataclass(frozen=True)
class ToolAgentContext:
    """Runtime context passed to the DeepSeek tool-calling agent."""

    question: str
    project_path: Path | None = None
    pdf_path: Path | None = None
    top_k: int = 3


@dataclass(frozen=True)
class ExecutedToolCall:
    """A local tool call executed after DeepSeek requested it."""

    name: str
    arguments: dict[str, Any]
    result_count: int


class DeepSeekToolCallingAgent:
    """DeepSeek agent that can decide which focused retrieval tools to call."""

    def __init__(
        self,
        settings: Settings | None = None,
        openai_client: Any | None = None,
    ) -> None:
        self._settings = settings or load_settings()
        self._openai_client = openai_client
        self._last_tool_calls: list[ExecutedToolCall] = []

    @property
    def last_tool_calls(self) -> tuple[ExecutedToolCall, ...]:
        """Return the tool calls executed during the last answer call."""
        return tuple(self._last_tool_calls)

    def answer(self, context: ToolAgentContext) -> str:
        """Answer a question by letting DeepSeek choose retrieval tool calls."""
        self._last_tool_calls = []

        if not self._settings.use_llm:
            return (
                "DeepSeek tool calling is disabled. Set PAPERCODE_USE_LLM=true "
                "before running a real tool-calling test."
            )

        if not self._settings.deepseek_api_key and self._openai_client is None:
            raise ValueError(
                "DEEPSEEK_API_KEY is required when PAPERCODE_USE_LLM=true."
            )

        client = self._openai_client or OpenAI(
            api_key=self._settings.deepseek_api_key,
            base_url=self._settings.deepseek_base_url,
        )
        messages = self._build_initial_messages(context)

        first_message = self._send_messages(
            client=client,
            messages=messages,
            tools=RETRIEVAL_TOOL_SPECS,
        )
        tool_calls = getattr(first_message, "tool_calls", None) or []

        if not tool_calls:
            return getattr(first_message, "content", "") or ""

        messages.append(self._assistant_tool_call_message(first_message))

        for tool_call in tool_calls:
            tool_result = self._execute_tool_call(tool_call, context)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )

        final_message = self._send_messages(
            client=client,
            messages=messages,
            tools=RETRIEVAL_TOOL_SPECS,
        )

        return getattr(final_message, "content", "") or ""

    def _build_initial_messages(self, context: ToolAgentContext) -> list[dict[str, Any]]:
        path_context = [
            f"project_path={context.project_path.as_posix() if context.project_path else ''}",
            f"pdf_path={context.pdf_path.as_posix() if context.pdf_path else ''}",
            f"top_k={context.top_k}",
        ]

        return [
            {
                "role": "system",
                "content": (
                    "You are PaperCode Agent, a research paper and source-code "
                    "analysis assistant. You have four focused retrieval tools: "
                    "search_paper, search_code, search_docs, and search_logs. "
                    "For paper-code alignment questions, call both search_paper "
                    "and search_code. For run instructions, project structure, "
                    "or dependencies, call search_docs. For experiments, errors, "
                    "metrics, commands, or debugging, call search_logs. Use the "
                    "provided paths unless the user gives better ones. Answer in "
                    "the user's language and do not invent files, pages, or symbols."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User question: {context.question}\n"
                    f"Available context: {'; '.join(path_context)}"
                ),
            },
        ]

    def _send_messages(
        self,
        client: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Any:
        response = client.chat.completions.create(
            model=self._settings.deepseek_chat_model,
            messages=messages,
            tools=tools,
            stream=False,
        )

        return response.choices[0].message

    def _assistant_tool_call_message(self, message: Any) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": getattr(message, "content", "") or "",
            "tool_calls": [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments or "{}",
                    },
                }
                for tool_call in message.tool_calls
            ],
        }

    def _execute_tool_call(self, tool_call: Any, context: ToolAgentContext) -> str:
        tool_name = tool_call.function.name

        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError as error:
            return json.dumps(
                {"error": f"Invalid tool arguments: {error}"},
                ensure_ascii=False,
            )

        if tool_name == "search_paper":
            result = self._execute_paper_search(arguments, context)
        elif tool_name == "search_code":
            result = self._execute_code_search(arguments, context)
        elif tool_name == "search_docs":
            result = self._execute_doc_search(arguments, context)
        elif tool_name == "search_logs":
            result = self._execute_log_search(arguments, context)
        else:
            result = {"error": f"Unsupported tool: {tool_name}"}

        result_count = len(result) if isinstance(result, list) else 0
        self._last_tool_calls.append(
            ExecutedToolCall(
                name=tool_name,
                arguments=arguments,
                result_count=result_count,
            )
        )

        return json.dumps(result, ensure_ascii=False)

    def _execute_paper_search(
        self,
        arguments: dict[str, Any],
        context: ToolAgentContext,
    ) -> list[Evidence] | dict[str, str]:
        pdf_path = _path_or_none(arguments.get("pdf_path"), context.pdf_path)

        if pdf_path is None:
            return {"error": "pdf_path is required for search_paper"}

        return paper_search_tool(
            pdf_path=pdf_path,
            query=_query_from_arguments(arguments, context),
            top_k=_top_k_from_arguments(arguments, context),
        )

    def _execute_code_search(
        self,
        arguments: dict[str, Any],
        context: ToolAgentContext,
    ) -> list[Evidence] | dict[str, str]:
        project_path = _path_or_none(arguments.get("project_path"), context.project_path)

        if project_path is None:
            return {"error": "project_path is required for search_code"}

        return code_search_tool(
            project_path=project_path,
            query=_query_from_arguments(arguments, context),
            top_k=_top_k_from_arguments(arguments, context),
        )

    def _execute_doc_search(
        self,
        arguments: dict[str, Any],
        context: ToolAgentContext,
    ) -> list[Evidence] | dict[str, str]:
        project_path = _path_or_none(arguments.get("project_path"), context.project_path)

        if project_path is None:
            return {"error": "project_path is required for search_docs"}

        return doc_search_tool(
            project_path=project_path,
            query=_query_from_arguments(arguments, context),
            top_k=_top_k_from_arguments(arguments, context),
        )

    def _execute_log_search(
        self,
        arguments: dict[str, Any],
        context: ToolAgentContext,
    ) -> list[Evidence] | dict[str, str]:
        project_path = _path_or_none(arguments.get("project_path"), context.project_path)

        if project_path is None:
            return {"error": "project_path is required for search_logs"}

        return log_search_tool(
            project_path=project_path,
            query=_query_from_arguments(arguments, context),
            top_k=_top_k_from_arguments(arguments, context),
        )


def _query_from_arguments(
    arguments: dict[str, Any],
    context: ToolAgentContext,
) -> str:
    return str(arguments.get("query") or context.question)


def _top_k_from_arguments(
    arguments: dict[str, Any],
    context: ToolAgentContext,
) -> int:
    return int(arguments.get("top_k") or context.top_k)


def _path_or_none(value: object, fallback: Path | None) -> Path | None:
    text = str(value or "").strip()

    if text:
        return Path(text)

    return fallback
