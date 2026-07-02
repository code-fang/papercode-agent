from papercode_agent.retrieval.code_retriever import CodeSearchResult
from papercode_agent.retrieval.paper_retriever import PaperSearchResult
from papercode_agent.retrieval.doc_retriever import DocSearchResult
from papercode_agent.retrieval.log_retriever import LogSearchResult


class AnswerGenerator:
    """Generate structured answers from retrieved evidence."""

    def generate_system_answer(self, query: str) -> str:
        """Generate an answer for identity and capability questions."""
        return "\n".join(
            [
                "结论：",
                "我是 PaperCode Agent，一个面向科研项目的论文-源码联合分析助手。",
                "",
                "我能做什么：",
                "1. 解析论文 PDF、源码、README、日志和实验结果。",
                "2. 使用 RAG 检索相关论文段落、代码函数、项目文档和实验文件。",
                "3. 通过 LangGraph 编排问题分类、检索路由、证据融合、答案生成和校验。",
                "4. 在启用 LLM 时，使用 DeepSeek 基于证据整理回答。",
                "",
                "适合提问：",
                "你可以问“论文中的 graph pooling 在代码哪里实现？”、"
                "“GraphCNN 类的作用是什么？”、"
                "“如何运行实验？”这类和论文、代码、项目相关的问题。",
                "",
                "当前问题：",
                query,
            ]
        )

    def generate_chitchat_answer(self, query: str) -> str:
        """Generate a concise answer for casual chat."""
        return "\n".join(
            [
                "结论：",
                "你好，我是 PaperCode Agent。很高兴和你一起分析论文与源码。",
                "",
                "建议下一步：",
                "你可以给我一个论文概念、函数名、模块名或实验问题，我会尽量基于证据回答。",
                "",
                "当前问题：",
                query,
            ]
        )

    # 论文+代码问题回答方法
    def generate_alignment_answer(
        self,
        query: str,
        paper_results: list[PaperSearchResult],
        code_results: list[CodeSearchResult],
        doc_results: list[DocSearchResult] | None = None,
    ) -> str:
        """Generate a paper-code alignment answer from evidence."""
        lines: list[str] = []
        doc_results = doc_results or []

        lines.append("结论：")
        if paper_results and code_results:
            best_code = code_results[0].chunk
            lines.append(
                f"当前证据显示，问题“{query}”可能与源码中的 "
                f"{best_code.file_path.name} / {best_code.symbol_name} 有关。"
            )
        else:
            lines.append("当前证据不足，无法确认论文设计与源码实现的对应关系。")

        lines.append("")
        lines.append("论文依据：")
        if paper_results:
            for index, result in enumerate(paper_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. paper={chunk.paper_id}, page={chunk.page}, "
                    f"chunk={chunk.chunk_id}, score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关论文证据。")

        lines.append("")
        lines.append("代码依据：")
        if code_results:
            for index, result in enumerate(code_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. file={chunk.file_path.as_posix()}, symbol={chunk.symbol_name}, "
                    f"type={chunk.symbol_type}, lines={chunk.start_line}-{chunk.end_line}, "
                    f"score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关代码证据。")

        lines.append("")
        lines.append("项目文档依据：")
        if doc_results:
            for index, result in enumerate(doc_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. file={chunk.file_path.as_posix()}, "
                    f"section={chunk.section}, score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关项目文档证据。")

        lines.append("")
        lines.append("详细解释：")
        if paper_results and code_results:
            lines.append(
                "以上结果只是基于关键词检索得到的候选对应关系。"
                "论文证据说明该概念在论文中出现的位置，代码证据说明源码中可能相关的实现位置。"
                "后续需要结合更精细的代码解析和语义检索确认是否为真实设计映射。"
            )
        else:
            lines.append("由于论文证据或代码证据缺失，暂时不能给出可靠解释。")

        lines.append("")
        lines.append("不确定点：")
        lines.append("当前版本使用关键词匹配，不具备语义理解能力，可能漏检或误排。")

        lines.append("")
        lines.append("建议下一步：")
        lines.append(
            "优先人工阅读排名最高的论文 page 和代码 file/line，确认概念是否真正对应。"
        )

        return "\n".join(lines)

    def _preview(self, text: str, max_length: int = 300) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= max_length:
            return normalized
        return normalized[:max_length] + "..."

    # 论文问题回答方法
    def generate_paper_answer(
        self,
        query: str,
        paper_results: list[PaperSearchResult],
    ) -> str:
        """Generate a paper-only answer from paper evidence."""
        lines: list[str] = []

        lines.append("结论：")
        if paper_results:
            lines.append(f"当前证据显示，问题“{query}”可以从以下论文片段中找到依据。")
        else:
            lines.append("当前证据不足，无法基于论文回答该问题。")

        lines.append("")
        lines.append("论文依据：")
        if paper_results:
            for index, result in enumerate(paper_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. paper={chunk.paper_id}, page={chunk.page}, "
                    f"chunk={chunk.chunk_id}, score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关论文证据。")

        lines.append("")
        lines.append("代码依据：")
        lines.append("该问题属于论文问题，当前回答不需要代码证据。")

        lines.append("")
        lines.append("项目文档依据：")
        lines.append("该问题属于论文问题，当前回答不需要项目文档证据。")

        lines.append("")
        lines.append("详细解释：")
        if paper_results:
            lines.append(
                "以上回答仅基于检索到的论文片段，后续可通过章节级解析提高定位精度。"
            )
        else:
            lines.append("由于缺少论文证据，暂时不能给出可靠解释。")

        lines.append("")
        lines.append("不确定点：")
        lines.append("当前版本使用关键词匹配，可能漏掉语义相关但关键词不同的论文段落。")

        lines.append("")
        lines.append("建议下一步：")
        lines.append("优先阅读排名最高的论文 page，并考虑改进为章节级或向量检索。")

        return "\n".join(lines)

    # 代码问题回答方法
    def generate_code_answer(
        self,
        query: str,
        code_results: list[CodeSearchResult],
    ) -> str:
        """Generate a code-only answer from code evidence."""
        lines: list[str] = []

        lines.append("结论：")
        if code_results:
            best_code = code_results[0].chunk
            lines.append(
                f"当前证据显示，问题“{query}”最可能与 "
                f"{best_code.file_path.as_posix()} / {best_code.symbol_name} 有关。"
            )
        else:
            lines.append("当前证据不足，无法基于源码回答该问题。")

        lines.append("")
        lines.append("论文依据：")
        lines.append("该问题属于代码问题，当前回答不需要论文证据。")

        lines.append("")
        lines.append("代码依据：")
        if code_results:
            for index, result in enumerate(code_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. file={chunk.file_path.as_posix()}, "
                    f"symbol={chunk.symbol_name}, type={chunk.symbol_type}, "
                    f"lines={chunk.start_line}-{chunk.end_line}, score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关代码证据。")

        lines.append("")
        lines.append("项目文档依据：")
        lines.append("该问题属于代码问题，当前回答不需要项目文档证据。")

        lines.append("")
        lines.append("详细解释：")
        if code_results:
            lines.append("以上结果基于函数、类名和代码文本关键词检索，行号可作为人工阅读入口。")
        else:
            lines.append("由于缺少代码证据，暂时不能给出可靠解释。")

        lines.append("")
        lines.append("不确定点：")
        lines.append("当前版本尚未构建完整调用图，不能保证覆盖所有相关实现路径。")

        lines.append("")
        lines.append("建议下一步：")
        lines.append("优先阅读排名最高的 file/line，后续可加入 symbol index 和调用图。")

        return "\n".join(lines)

    def generate_doc_answer(
        self,
        query: str,
        doc_results: list[DocSearchResult],
    ) -> str:
        """Generate an answer from project documentation evidence."""
        lines: list[str] = []

        lines.append("结论：")
        if doc_results:
            lines.append(f"当前证据显示，问题“{query}”可以从项目文档中找到依据。")
        else:
            lines.append("当前证据不足，无法基于项目文档回答该问题。")

        lines.append("")
        lines.append("论文依据：")
        lines.append("该问题主要依赖项目文档，当前回答不要求论文证据。")

        lines.append("")
        lines.append("代码依据：")
        lines.append("该问题主要依赖项目文档，当前回答不要求代码证据。")

        lines.append("")
        lines.append("项目文档依据：")
        if doc_results:
            for index, result in enumerate(doc_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. file={chunk.file_path.as_posix()}, "
                    f"section={chunk.section}, score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关项目文档证据。")

        lines.append("")
        lines.append("详细解释：")
        if doc_results:
            lines.append("以上回答基于 README、依赖配置或项目文档中的文本证据。")
        else:
            lines.append("由于缺少项目文档证据，暂时不能给出可靠解释。")

        lines.append("")
        lines.append("不确定点：")
        lines.append("当前版本尚未解析脚本参数、日志和结果文件，因此实验类回答仍可能不完整。")

        lines.append("")
        lines.append("建议下一步：")
        lines.append("优先阅读排名最高的 README/config 文档，并补充脚本和日志解析。")

        return "\n".join(lines)

    def generate_experiment_answer(
        self,
        query: str,
        doc_results: list[DocSearchResult],
        log_results: list[LogSearchResult],
    ) -> str:
        """Generate an experiment answer from docs, scripts, logs, and results."""
        lines: list[str] = []

        lines.append("结论：")
        if doc_results or log_results:
            lines.append(f"当前证据显示，问题“{query}”可以从项目文档或实验文件中找到依据。")
        else:
            lines.append("当前证据不足，无法基于项目文档或实验文件回答该问题。")

        lines.append("")
        lines.append("论文依据：")
        lines.append("该问题主要依赖项目文档、脚本、日志或结果文件，当前回答不要求论文证据。")

        lines.append("")
        lines.append("代码依据：")
        lines.append("该问题主要依赖实验相关文件，当前回答不要求源码证据。")

        lines.append("")
        lines.append("项目文档依据：")
        if doc_results:
            for index, result in enumerate(doc_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. file={chunk.file_path.as_posix()}, "
                    f"section={chunk.section}, score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关项目文档证据。")

        lines.append("")
        lines.append("实验/日志依据：")
        if log_results:
            for index, result in enumerate(log_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. file={chunk.file_path.as_posix()}, "
                    f"lines={chunk.line_start}-{chunk.line_end}, "
                    f"score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关实验脚本、日志或结果证据。")

        lines.append("")
        lines.append("详细解释：")
        if doc_results or log_results:
            lines.append("以上回答基于 README/config 以及脚本、日志或结果文件中的文本证据。")
        else:
            lines.append("由于缺少实验相关证据，暂时不能给出可靠解释。")

        lines.append("")
        lines.append("不确定点：")
        lines.append("当前版本尚未解析脚本参数结构或 CSV 列语义，因此实验回答仍是文本检索级别。")

        lines.append("")
        lines.append("建议下一步：")
        lines.append("优先阅读排名最高的 README、脚本、日志或结果文件，并补充结构化解析。")

        return "\n".join(lines)

    def generate_debug_answer(
        self,
        query: str,
        code_results: list[CodeSearchResult],
        log_results: list[LogSearchResult],
    ) -> str:
        """Generate a debug answer from code and log evidence."""
        lines: list[str] = []

        lines.append("结论：")
        if code_results or log_results:
            lines.append(f"当前证据显示，问题“{query}”可以从源码或日志中找到排查入口。")
        else:
            lines.append("当前证据不足，无法基于源码或日志定位问题。")

        lines.append("")
        lines.append("论文依据：")
        lines.append("该问题属于调试问题，当前回答不要求论文证据。")

        lines.append("")
        lines.append("代码依据：")
        if code_results:
            for index, result in enumerate(code_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. file={chunk.file_path.as_posix()}, "
                    f"symbol={chunk.symbol_name}, type={chunk.symbol_type}, "
                    f"lines={chunk.start_line}-{chunk.end_line}, score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关代码证据。")

        lines.append("")
        lines.append("实验/日志依据：")
        if log_results:
            for index, result in enumerate(log_results, start=1):
                chunk = result.chunk
                preview = self._preview(chunk.text)
                lines.append(
                    f"{index}. file={chunk.file_path.as_posix()}, "
                    f"lines={chunk.line_start}-{chunk.line_end}, "
                    f"score={result.score:.2f}"
                )
                lines.append(f"   {preview}")
        else:
            lines.append("未检索到相关日志、脚本或结果证据。")

        lines.append("")
        lines.append("项目文档依据：")
        lines.append("调试问题优先依赖源码和运行证据，必要时可继续检索 README/config。")

        lines.append("")
        lines.append("详细解释：")
        if code_results or log_results:
            lines.append("以上证据给出可能相关的源码位置和运行现象，仍需要人工结合报错上下文确认。")
        else:
            lines.append("由于缺少源码或日志证据，暂时不能给出可靠解释。")

        lines.append("")
        lines.append("不确定点：")
        lines.append("当前版本还不能执行程序或复现错误，只能基于已有文本证据排查。")

        lines.append("")
        lines.append("建议下一步：")
        lines.append("补充完整 traceback、运行命令或日志文件，以提高定位可靠性。")

        return "\n".join(lines)
