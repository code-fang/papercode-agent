import {
  AlertCircle,
  CheckCircle2,
  Loader2,
  MessageSquareText,
  Send,
  Sparkles,
} from "lucide-react";
import type { ChatMessage, SettingsResponse } from "../types";
import { GraphFlow } from "./GraphFlow";
import { StatusPill } from "./StatusPill";

type ChatPanelProps = {
  messages: ChatMessage[];
  question: string;
  settings?: SettingsResponse;
  loading: boolean;
  latestResponse?: ChatMessage["response"];
  onQuestionChange: (question: string) => void;
  onSubmit: () => void;
};

export function ChatPanel({
  messages,
  question,
  settings,
  loading,
  latestResponse,
  onQuestionChange,
  onSubmit,
}: ChatPanelProps) {
  return (
    <section className="flex min-h-[620px] flex-col border-r border-rule bg-white lg:min-h-[calc(100vh-230px)]">
      <div className="border-b border-rule px-4 py-4">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-ink">
            <MessageSquareText className="h-4 w-4 text-scholar" />
            AI 对话
          </div>
          <StatusPill tone={settings?.use_llm ? "green" : "amber"}>
            <Sparkles className="mr-1 h-3.5 w-3.5" />
            {settings?.use_llm ? "LLM 已启用" : "LLM 保护模式"}
          </StatusPill>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-2 text-xs text-slate-500">
          <Runtime label="向量库" value={settings?.vector_store ?? "unknown"} />
          <Runtime label="重排器" value={settings?.reranker_provider ?? "none"} />
          <Runtime label="嵌入模型" value={settings?.embedding_provider ?? "local"} />
          <Runtime label="LangSmith" value={settings?.langsmith_tracing ? "on" : "off"} />
        </div>
      </div>

      <GraphFlow response={latestResponse} loading={loading} />

      <div className="flex-1 overflow-y-auto px-4 py-4">
        <div className="space-y-4">
          {messages.map((message) => (
            <div
              key={message.id}
              className={`${
                message.role === "user"
                  ? "ml-8 border-scholar bg-white"
                  : "mr-4 border-rule bg-white"
              } border px-3 py-3`}
            >
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-400">
                  {message.role === "user" ? "用户问题" : "助手回答"}
                </span>
                {message.response?.verification?.is_supported !== undefined ? (
                  <StatusPill
                    tone={
                      message.response.verification.is_supported ? "green" : "amber"
                    }
                  >
                    {message.response.verification.is_supported ? (
                      <CheckCircle2 className="mr-1 h-3.5 w-3.5" />
                    ) : (
                      <AlertCircle className="mr-1 h-3.5 w-3.5" />
                    )}
                    {message.response.verification.is_supported
                      ? "证据支持"
                      : "证据不足"}
                  </StatusPill>
                ) : null}
              </div>
              <p className="whitespace-pre-wrap text-sm leading-6 text-slate-700">
                {message.content}
              </p>

              {message.response ? (
                <div className="mt-3 border-t border-rule pt-3">
                  <div className="flex flex-wrap gap-2">
                    <StatusPill tone="blue">
                      {message.response.question_type}
                    </StatusPill>
                    {message.response.search_query ? (
                      <StatusPill>{message.response.search_query}</StatusPill>
                    ) : null}
                    <StatusPill>
                      置信度{" "}
                      {Number(
                        message.response.verification.confidence ?? 0,
                      ).toFixed(2)}
                    </StatusPill>
                  </div>
                </div>
              ) : null}
            </div>
          ))}

          {loading ? (
            <div className="mr-4 flex items-center gap-2 border border-rule bg-white px-3 py-3 text-sm text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin" />
              正在运行 LangGraph 检索与验证...
            </div>
          ) : null}
        </div>
      </div>

      <div className="border-t border-rule bg-white px-4 py-4">
        <label className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
          提问
        </label>
        <textarea
          value={question}
          onChange={(event) => onQuestionChange(event.target.value)}
          onKeyDown={(event) => {
            if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
              onSubmit();
            }
          }}
          rows={4}
          className="mt-2 w-full resize-none border border-rule bg-paper px-3 py-3 text-sm leading-6 text-ink outline-none transition placeholder:text-slate-400 focus:border-scholar focus:bg-white"
          placeholder="论文中的 graph pooling 在代码哪里实现？"
        />
        <button
          type="button"
          onClick={onSubmit}
          disabled={loading || !question.trim()}
          className="mt-3 inline-flex w-full items-center justify-center gap-2 bg-ink px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-scholar disabled:cursor-not-allowed disabled:bg-slate-300"
        >
          {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
          运行 Agent
        </button>
      </div>
    </section>
  );
}

function Runtime({ label, value }: { label: string; value: string }) {
  return (
    <div className="border border-rule bg-white px-2.5 py-2">
      <div className="truncate font-mono text-[11px] text-ink">{value}</div>
      <div className="mt-0.5 text-[10px] uppercase tracking-[0.12em]">
        {label}
      </div>
    </div>
  );
}
