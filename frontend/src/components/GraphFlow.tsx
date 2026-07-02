import { CheckCircle2, GitBranch, RotateCcw } from "lucide-react";
import type { ChatResponse } from "../types";
import { StatusPill } from "./StatusPill";

type GraphFlowProps = {
  response?: ChatResponse;
  loading: boolean;
};

type RouteKey = "paper" | "code" | "mixed" | "none";

const routeLabels: Record<RouteKey, string> = {
  paper: "论文检索",
  code: "代码检索",
  mixed: "混合检索",
  none: "跳过检索",
};

const routeDescriptions: Record<RouteKey, string> = {
  paper: "retrieve_paper",
  code: "retrieve_code",
  mixed: "retrieve_mixed",
  none: "no_retrieval",
};

export function GraphFlow({ response, loading }: GraphFlowProps) {
  const activeRoute = routeFromQuestionType(response?.question_type);
  const hasResult = Boolean(response);
  const refined = Number(response?.retry_count ?? 0) > 0;
  const needsMoreEvidence = Boolean(response?.verification?.need_more_evidence);

  return (
    <section className="border-b border-rule bg-paper px-4 py-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-semibold text-ink">
          <GitBranch className="h-4 w-4 text-scholar" />
          LangGraph 流程图
        </div>
        <div className="flex flex-wrap gap-2">
          <StatusPill tone={loading ? "amber" : hasResult ? "green" : "neutral"}>
            {loading ? "运行中" : hasResult ? "已有运行结果" : "等待提问"}
          </StatusPill>
          {response?.question_type ? (
            <StatusPill tone="blue">{response.question_type}</StatusPill>
          ) : null}
        </div>
      </div>

      <div>
        <div>
          <div className="grid grid-cols-2 gap-2 xl:grid-cols-4">
            <FlowNode active={hasResult || loading} title="开始" subtitle="START" />
            <FlowNode
              active={hasResult || loading}
              title="问题分类"
              subtitle="classify_question"
            />
            <FlowNode
              active={hasResult || loading}
              title="制定计划"
              subtitle="make_plan"
            />
            <FlowNode
              active={hasResult || loading}
              title="条件路由"
              subtitle="select_retrieval_node"
              emphasized
            />
          </div>

          <div className="my-3 grid grid-cols-[1fr_auto_1fr] items-center gap-3">
            <div className="h-px bg-rule" />
            <span className="text-xs font-semibold uppercase tracking-[0.16em] text-slate-400">
              条件边
            </span>
            <div className="h-px bg-rule" />
          </div>

          <div className="grid grid-cols-4 gap-2">
            {(["paper", "code", "mixed", "none"] as RouteKey[]).map((route) => (
              <FlowNode
                key={route}
                active={activeRoute === route}
                title={routeLabels[route]}
                subtitle={routeDescriptions[route]}
                muted={hasResult && activeRoute !== route}
              />
            ))}
          </div>

          <div className="my-3 grid grid-cols-[1fr_auto_1fr] items-center gap-3">
            <div className="h-px bg-rule" />
            <span className="text-xs font-semibold uppercase tracking-[0.16em] text-slate-400">
              汇合
            </span>
            <div className="h-px bg-rule" />
          </div>

          <div className="grid grid-cols-2 gap-2 xl:grid-cols-4">
            <FlowNode
              active={hasResult || loading}
              title="合并证据"
              subtitle="merge_evidence"
            />
            <FlowNode
              active={hasResult || loading}
              title="生成回答"
              subtitle="generate_answer"
            />
            <FlowNode
              active={hasResult || loading}
              title="验证答案"
              subtitle="verify_answer"
              emphasized={needsMoreEvidence || refined}
            />
            <FlowNode
              active={hasResult && !needsMoreEvidence}
              title="结束"
              subtitle="END"
            />
          </div>

          <div className="mt-3 grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-2">
            <div className="border border-dashed border-rule bg-white px-3 py-2 text-xs leading-5 text-slate-500">
              如果验证发现证据不足，流程会进入查询改写，然后回到条件路由重新检索。
            </div>
            <RotateCcw className="h-4 w-4 text-slate-400" />
            <FlowNode
              active={refined || needsMoreEvidence}
              title="改写查询"
              subtitle="refine_query"
              emphasized
            />
          </div>
        </div>
      </div>
    </section>
  );
}

function FlowNode({
  title,
  subtitle,
  active,
  muted = false,
  emphasized = false,
}: {
  title: string;
  subtitle: string;
  active: boolean;
  muted?: boolean;
  emphasized?: boolean;
}) {
  return (
    <div
      className={`min-h-[68px] border px-3 py-2 transition ${
        active
          ? emphasized
            ? "border-citation bg-emerald-50 text-ink"
            : "border-scholar bg-white text-ink shadow-sm"
          : muted
            ? "border-rule bg-slate-50 text-slate-400"
            : "border-rule bg-white text-slate-500"
      }`}
    >
      <div className="flex items-center gap-1.5 text-sm font-semibold">
        {active ? <CheckCircle2 className="h-3.5 w-3.5 text-citation" /> : null}
        <span className="truncate">{title}</span>
      </div>
      <div className="mt-1 truncate font-mono text-[11px] text-slate-400">
        {subtitle}
      </div>
    </div>
  );
}

function routeFromQuestionType(questionType?: string): RouteKey | undefined {
  if (!questionType) {
    return undefined;
  }

  if (questionType === "paper_question") {
    return "paper";
  }

  if (questionType === "code_question") {
    return "code";
  }

  if (
    [
      "paper_code_alignment",
      "project_overview",
      "experiment_question",
      "debug_question",
    ].includes(questionType)
  ) {
    return "mixed";
  }

  return "none";
}
