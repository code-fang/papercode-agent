import {
  Archive,
  BookOpen,
  Code2,
  Database,
  FileCog,
  FileText,
  FolderTree,
  ScrollText,
} from "lucide-react";
import type { ProjectFile } from "../types";
import { StatusPill } from "./StatusPill";

type FileTreeProps = {
  files: ProjectFile[];
  selectedPath: string;
  onSelect: (file: ProjectFile) => void;
};

const typeLabels: Record<string, string> = {
  paper: "论文",
  code: "源码",
  doc: "文档",
  config: "配置",
  log: "日志",
  result: "结果",
  archive: "归档",
};

const iconByType = {
  paper: BookOpen,
  code: Code2,
  doc: FileText,
  config: FileCog,
  log: ScrollText,
  result: Database,
  archive: Archive,
};

const typeOrder = ["paper", "code", "doc", "config", "log", "result", "archive"];

export function FileTree({ files, selectedPath, onSelect }: FileTreeProps) {
  const grouped = files.reduce<Record<string, ProjectFile[]>>((acc, file) => {
    acc[file.file_type] = [...(acc[file.file_type] ?? []), file];
    return acc;
  }, {});

  const orderedTypes = [
    ...typeOrder.filter((type) => grouped[type]),
    ...Object.keys(grouped).filter((type) => !typeOrder.includes(type)),
  ];

  return (
    <aside className="flex min-h-[560px] flex-col border-r border-rule bg-paper lg:min-h-[calc(100vh-230px)]">
      <div className="border-b border-rule px-4 py-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-ink">
          <FolderTree className="h-4 w-4 text-scholar" />
          项目文件
        </div>
        <p className="mt-1 text-xs leading-5 text-slate-500">
          论文、源码、文档、日志和索引产物会在这里分类展示。
        </p>
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-3">
        {orderedTypes.length === 0 ? (
          <div className="border border-dashed border-rule bg-white px-3 py-6 text-center text-sm text-slate-500">
            扫描项目后，这里会显示文件树。
          </div>
        ) : (
          orderedTypes.map((type) => {
            const Icon = iconByType[type as keyof typeof iconByType] ?? FileText;
            const items = grouped[type];

            return (
              <section key={type} className="mb-5">
                <div className="mb-2 flex items-center justify-between">
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.16em] text-slate-500">
                    <Icon className="h-3.5 w-3.5" />
                    {typeLabels[type] ?? type}
                  </div>
                  <StatusPill>{items.length}</StatusPill>
                </div>

                <div className="space-y-1">
                  {items.map((file) => {
                    const active = file.path === selectedPath;
                    return (
                      <button
                        key={`${file.file_type}-${file.path}`}
                        type="button"
                        onClick={() => onSelect(file)}
                        className={`w-full border px-2.5 py-2 text-left text-sm transition ${
                          active
                            ? "border-scholar bg-white text-scholar shadow-sm"
                            : "border-transparent text-slate-700 hover:border-rule hover:bg-white"
                        }`}
                      >
                        <span className="block truncate font-medium">
                          {file.path.split("/").at(-1)}
                        </span>
                        <span className="mt-0.5 block truncate font-mono text-[11px] text-slate-400">
                          {file.path}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </section>
            );
          })
        )}
      </div>
    </aside>
  );
}
