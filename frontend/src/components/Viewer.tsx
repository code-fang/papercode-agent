import {
  BookOpen,
  CheckCircle2,
  Code2,
  Database,
  FileSearch,
  GitBranch,
  Loader2,
} from "lucide-react";
import type { Evidence, ProjectFile, ProjectIndexResponse } from "../types";
import { StatusPill } from "./StatusPill";

type ViewerProps = {
  selectedFile?: ProjectFile;
  evidence: Evidence[];
  indexSummary?: ProjectIndexResponse;
  loading: boolean;
};

function evidenceTitle(item: Evidence) {
  if (item.source_type === "paper") {
    return `${item.paper_id ?? "论文"}${item.page ? ` · 第 ${item.page} 页` : ""}`;
  }

  if (item.source_type === "code") {
    return `${item.file_path ?? "源码"}${
      item.symbol_name ? ` · ${item.symbol_name}` : ""
    }`;
  }

  return item.title ?? item.file_path ?? item.source_id ?? "证据来源";
}

function lineLabel(item: Evidence) {
  const start = item.start_line ?? item.line_start;
  const end = item.end_line ?? item.line_end;

  if (!start && !end) {
    return null;
  }

  return `行 ${start ?? "?"}-${end ?? start ?? "?"}`;
}

export function Viewer({
  selectedFile,
  evidence,
  indexSummary,
  loading,
}: ViewerProps) {
  const primaryEvidence = evidence[0];

  return (
    <aside className="flex min-h-[620px] flex-col bg-paper lg:min-h-[calc(100vh-230px)]">
      <div className="border-b border-rule px-4 py-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-ink">
          <FileSearch className="h-4 w-4 text-citation" />
          证据面板
        </div>
        <p className="mt-1 text-xs leading-5 text-slate-500">
          展示检索证据、代码行号、论文页码和向量索引状态。
        </p>

        <div className="mt-3 flex flex-wrap gap-2">
          <StatusPill tone={indexSummary?.persisted_vectors ? "green" : "neutral"}>
            <Database className="mr-1 h-3.5 w-3.5" />
            {indexSummary?.persisted_vectors ?? 0} 向量
          </StatusPill>
          <StatusPill tone={evidence.length ? "blue" : "neutral"}>
            <GitBranch className="mr-1 h-3.5 w-3.5" />
            {evidence.length} 条证据
          </StatusPill>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto px-4 py-4">
        <section className="grid grid-cols-3 gap-2">
          <Metric label="论文块" value={indexSummary?.paper_chunks ?? 0} />
          <Metric label="代码块" value={indexSummary?.code_chunks ?? 0} />
          <Metric
            label="文档/日志"
            value={(indexSummary?.doc_chunks ?? 0) + (indexSummary?.log_chunks ?? 0)}
          />
        </section>

        <section className="mt-4 border border-rule bg-white px-3 py-3">
          <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-ink">
            {selectedFile?.file_type === "code" ? (
              <Code2 className="h-4 w-4 text-scholar" />
            ) : (
              <BookOpen className="h-4 w-4 text-citation" />
            )}
            当前来源
          </div>
          <p className="break-all font-mono text-xs leading-5 text-slate-600">
            {selectedFile?.path ?? "尚未选择来源"}
          </p>
        </section>

        <section className="mt-4">
          <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-ink">
            <CheckCircle2 className="h-4 w-4 text-citation" />
            最高相关证据
          </div>

          {loading ? (
            <div className="flex h-48 items-center justify-center gap-2 border border-rule bg-white text-sm text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin" />
              等待后端返回证据...
            </div>
          ) : primaryEvidence ? (
            <article className="source-paper min-h-[300px]">
              <div className="mb-4 flex flex-wrap items-center gap-2">
                <StatusPill tone="blue">{primaryEvidence.source_type}</StatusPill>
                {lineLabel(primaryEvidence) ? (
                  <StatusPill>{lineLabel(primaryEvidence)}</StatusPill>
                ) : null}
                {primaryEvidence.score !== undefined ? (
                  <StatusPill tone="green">
                    分数 {primaryEvidence.score.toFixed(2)}
                  </StatusPill>
                ) : null}
              </div>
              <p className="whitespace-pre-wrap text-sm leading-7 text-slate-800">
                {primaryEvidence.text}
              </p>
            </article>
          ) : (
            <p className="border border-dashed border-rule bg-white px-3 py-6 text-sm leading-6 text-slate-500">
              提问后，最相关的论文或代码片段会显示在这里。
            </p>
          )}
        </section>

        <section className="mt-4">
          <div className="mb-2 text-sm font-semibold text-ink">证据列表</div>
          <div className="space-y-3">
            {evidence.length ? (
              evidence.slice(0, 8).map((item, index) => (
                <button
                  key={`${item.source_type}-${item.source_id}-${index}`}
                  type="button"
                  className="w-full border border-rule bg-white px-3 py-3 text-left transition hover:border-scholar"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-sm font-semibold text-ink">
                      {evidenceTitle(item)}
                    </span>
                    {item.score !== undefined ? (
                      <span className="font-mono text-[11px] text-slate-400">
                        {item.score.toFixed(2)}
                      </span>
                    ) : null}
                  </div>
                  <p className="mt-2 line-clamp-3 text-xs leading-5 text-slate-500">
                    {item.text}
                  </p>
                </button>
              ))
            ) : (
              <p className="border border-dashed border-rule bg-white px-3 py-6 text-sm leading-6 text-slate-500">
                暂无证据。请先在中间对话框提问。
              </p>
            )}
          </div>
        </section>
      </div>
    </aside>
  );
}

function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div className="border border-rule bg-white px-2 py-3">
      <div className="font-mono text-lg font-semibold text-ink">{value}</div>
      <div className="mt-1 text-[10px] uppercase tracking-[0.12em] text-slate-400">
        {label}
      </div>
    </div>
  );
}
