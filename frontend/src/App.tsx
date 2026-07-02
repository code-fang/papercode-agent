import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FolderSearch,
  Loader2,
  RefreshCw,
  Settings2,
} from "lucide-react";
import { ChatPanel } from "./components/ChatPanel";
import { FileTree } from "./components/FileTree";
import { StatusPill } from "./components/StatusPill";
import { Viewer } from "./components/Viewer";
import { demoEvidence, demoFiles, initialMessages } from "./data/demo";
import {
  askAgent,
  getHealth,
  getSettings,
  indexProject,
  listProjectFiles,
} from "./lib/api";
import type {
  ChatMessage,
  Evidence,
  ProjectFile,
  ProjectIndexResponse,
  SettingsResponse,
} from "./types";

const defaultQuestion = "论文中的 graph pooling 在代码哪里实现？";

export default function App() {
  const [projectPath, setProjectPath] = useState("");
  const [pdfPath, setPdfPath] = useState("");
  const [collectionName, setCollectionName] = useState("powerful_gnns");
  const [topK, setTopK] = useState(3);
  const [persistIndex, setPersistIndex] = useState(true);
  const [useLlm, setUseLlm] = useState(false);
  const [question, setQuestion] = useState(defaultQuestion);
  const [files, setFiles] = useState<ProjectFile[]>(demoFiles);
  const [selectedFile, setSelectedFile] = useState<ProjectFile | undefined>(
    demoFiles[1],
  );
  const [evidence, setEvidence] = useState<Evidence[]>(demoEvidence);
  const [messages, setMessages] = useState<ChatMessage[]>(initialMessages);
  const [settings, setSettings] = useState<SettingsResponse | undefined>();
  const [indexSummary, setIndexSummary] = useState<
    ProjectIndexResponse | undefined
  >();
  const [apiOnline, setApiOnline] = useState<boolean | undefined>();
  const [busy, setBusy] = useState<"scan" | "index" | "chat" | undefined>();
  const [error, setError] = useState<string | undefined>();

  const fileCounts = useMemo(() => {
    return files.reduce<Record<string, number>>((acc, file) => {
      acc[file.file_type] = (acc[file.file_type] ?? 0) + 1;
      return acc;
    }, {});
  }, [files]);

  const latestResponse = useMemo(() => {
    return [...messages].reverse().find((message) => message.response)?.response;
  }, [messages]);

  useEffect(() => {
    void refreshRuntime();
  }, []);

  async function refreshRuntime() {
    try {
      const [health, runtimeSettings] = await Promise.all([
        getHealth(),
        getSettings(),
      ]);
      setApiOnline(health.status === "ok");
      setSettings(runtimeSettings);
      setUseLlm(runtimeSettings.use_llm);
      setError(undefined);
    } catch (caught) {
      setApiOnline(false);
      setError(formatError(caught));
    }
  }

  async function handleScan() {
    if (!projectPath.trim()) {
      setError("扫描前需要填写源码项目路径。");
      return;
    }

    setBusy("scan");
    setError(undefined);

    try {
      const scannedFiles = await listProjectFiles(projectPath.trim());
      setFiles(scannedFiles);
      setSelectedFile(scannedFiles[0]);
    } catch (caught) {
      setError(formatError(caught));
    } finally {
      setBusy(undefined);
    }
  }

  async function handleIndex() {
    if (!projectPath.trim() && !pdfPath.trim()) {
      setError("建索引前需要填写源码项目路径或论文 PDF 路径。");
      return;
    }

    setBusy("index");
    setError(undefined);

    try {
      const summary = await indexProject({
        projectPath: projectPath.trim(),
        pdfPath: pdfPath.trim(),
        persist: persistIndex,
        collectionName: collectionName.trim(),
      });
      setIndexSummary(summary);
    } catch (caught) {
      setError(formatError(caught));
    } finally {
      setBusy(undefined);
    }
  }

  async function handleAsk() {
    if (!question.trim()) {
      return;
    }

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: question.trim(),
    };

    setMessages((current) => [...current, userMessage]);
    setBusy("chat");
    setError(undefined);

    try {
      const response = await askAgent({
        question: question.trim(),
        projectPath: projectPath.trim(),
        pdfPath: pdfPath.trim(),
        topK,
        useLlm,
      });

      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: response.answer,
        response,
      };

      setMessages((current) => [...current, assistantMessage]);
      setEvidence(response.evidence);
      setSelectedFile(resolveEvidenceFile(response.evidence[0], files));
    } catch (caught) {
      setError(formatError(caught));
    } finally {
      setBusy(undefined);
    }
  }

  return (
    <div className="min-h-screen bg-paper text-ink">
      <header className="border-b border-rule bg-white">
        <div className="flex flex-col gap-4 px-4 py-4 lg:flex-row lg:items-center lg:justify-between lg:px-6">
          <div>
            <div className="flex flex-wrap items-center gap-3">
              <h1 className="text-xl font-semibold tracking-normal text-ink">
                PaperCode Agent
              </h1>
              <StatusPill tone={apiOnline ? "green" : "amber"}>
                {apiOnline ? (
                  <CheckCircle2 className="mr-1 h-3.5 w-3.5" />
                ) : (
                  <AlertCircle className="mr-1 h-3.5 w-3.5" />
                )}
                API {apiOnline ? "在线" : "离线"}
              </StatusPill>
              <StatusPill tone="blue">LangGraph + RAG 研究工作台</StatusPill>
            </div>
            <p className="mt-1 max-w-3xl text-sm leading-6 text-slate-500">
              在同一个界面中阅读论文、查看源码，并向 Agent 提出有证据支撑的问题。
            </p>
          </div>

          <button
            type="button"
            onClick={refreshRuntime}
            className="inline-flex items-center justify-center gap-2 border border-rule px-3 py-2 text-sm font-semibold text-slate-700 transition hover:border-scholar hover:text-scholar"
          >
            <RefreshCw className="h-4 w-4" />
            刷新运行状态
          </button>
        </div>
      </header>

      <section className="border-b border-rule bg-margin px-4 py-3 lg:px-6">
        <div className="grid gap-3 xl:grid-cols-[minmax(220px,1fr)_minmax(220px,1fr)_160px_160px_auto_auto]">
          <Field
            label="论文 PDF"
            value={pdfPath}
            onChange={setPdfPath}
            placeholder="D:\Python_VSCode\PaperCode_Agent\HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf"
          />
          <Field
            label="源码项目"
            value={projectPath}
            onChange={setProjectPath}
            placeholder="D:\Python_VSCode\PaperCode_Agent\powerful-gnns-master"
          />
          <Field
            label="集合名"
            value={collectionName}
            onChange={setCollectionName}
            placeholder="powerful_gnns"
          />
          <label className="block">
            <span className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
              Top K
            </span>
            <input
              value={topK}
              min={1}
              max={20}
              type="number"
              onChange={(event) => setTopK(Number(event.target.value))}
              className="mt-1 h-10 w-full border border-rule bg-white px-3 text-sm outline-none focus:border-scholar"
            />
          </label>

          <div className="flex items-end gap-2">
            <Toggle
              label="持久化"
              active={persistIndex}
              onChange={setPersistIndex}
            />
            <Toggle label="LLM" active={useLlm} onChange={setUseLlm} />
          </div>

          <div className="flex items-end gap-2">
            <ActionButton
              onClick={handleScan}
              loading={busy === "scan"}
              icon={<FolderSearch className="h-4 w-4" />}
            >
              扫描
            </ActionButton>
            <ActionButton
              onClick={handleIndex}
              loading={busy === "index"}
              icon={<Database className="h-4 w-4" />}
            >
              建索引
            </ActionButton>
          </div>
        </div>

        {error ? (
          <div className="mt-3 border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
            {error}
          </div>
        ) : null}
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-[300px_minmax(0,1fr)_420px]">
        <FileTree
          files={files}
          selectedPath={selectedFile?.path ?? ""}
          onSelect={setSelectedFile}
        />
        <ChatPanel
          messages={messages}
          question={question}
          settings={settings}
          loading={busy === "chat"}
          latestResponse={latestResponse}
          onQuestionChange={setQuestion}
          onSubmit={handleAsk}
        />
        <Viewer
          selectedFile={selectedFile}
          evidence={evidence}
          indexSummary={indexSummary}
          loading={busy === "chat"}
        />
      </div>

      <footer className="border-t border-rule bg-white px-4 py-3 text-xs text-slate-500 lg:px-6">
        <div className="flex flex-wrap items-center gap-2">
          <Settings2 className="h-3.5 w-3.5" />
          <span>{files.length} 个已扫描来源</span>
          <span>·</span>
          <span>源码 {fileCounts.code ?? 0}</span>
          <span>论文 {fileCounts.paper ?? 0}</span>
          <span>文档 {fileCounts.doc ?? 0}</span>
          {indexSummary?.manifest_path ? (
            <>
              <span>·</span>
              <span className="font-mono">{indexSummary.manifest_path}</span>
            </>
          ) : null}
        </div>
      </footer>
    </div>
  );
}

function Field({
  label,
  value,
  placeholder,
  onChange,
}: {
  label: string;
  value: string;
  placeholder: string;
  onChange: (value: string) => void;
}) {
  return (
    <label className="block">
      <span className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
        {label}
      </span>
      <input
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        className="mt-1 h-10 w-full border border-rule bg-white px-3 font-mono text-xs outline-none transition placeholder:text-slate-300 focus:border-scholar"
      />
    </label>
  );
}

function Toggle({
  label,
  active,
  onChange,
}: {
  label: string;
  active: boolean;
  onChange: (active: boolean) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onChange(!active)}
      className={`h-10 border px-3 text-sm font-semibold transition ${
        active
          ? "border-scholar bg-scholar text-white"
          : "border-rule bg-white text-slate-600 hover:border-scholar"
      }`}
    >
      {label}
    </button>
  );
}

function ActionButton({
  children,
  icon,
  loading,
  onClick,
}: {
  children: string;
  icon: ReactNode;
  loading: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={loading}
      className="inline-flex h-10 items-center justify-center gap-2 border border-ink bg-ink px-3 text-sm font-semibold text-white transition hover:border-scholar hover:bg-scholar disabled:cursor-wait disabled:border-slate-300 disabled:bg-slate-300"
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : icon}
      {children}
    </button>
  );
}

function resolveEvidenceFile(
  item: Evidence | undefined,
  files: ProjectFile[],
): ProjectFile | undefined {
  if (!item) {
    return undefined;
  }

  if (item.file_path) {
    const normalized = item.file_path.replaceAll("\\", "/");
    return (
      files.find((file) => file.path === normalized) ??
      files.find((file) => normalized.endsWith(file.path))
    );
  }

  if (item.source_type === "paper") {
    return files.find((file) => file.file_type === "paper");
  }

  return files[0];
}

function formatError(error: unknown) {
  if (error instanceof Error) {
    return error.message;
  }

  return "前端发生未知错误。";
}
