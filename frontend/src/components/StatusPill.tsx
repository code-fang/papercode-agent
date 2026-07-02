import type { ReactNode } from "react";

type StatusPillProps = {
  children: ReactNode;
  tone?: "neutral" | "green" | "blue" | "amber" | "red";
};

const toneClasses = {
  neutral: "border-slate-200 bg-white text-slate-600",
  green: "border-emerald-200 bg-emerald-50 text-emerald-700",
  blue: "border-sky-200 bg-sky-50 text-sky-700",
  amber: "border-amber-200 bg-amber-50 text-amber-700",
  red: "border-rose-200 bg-rose-50 text-rose-700",
};

export function StatusPill({ children, tone = "neutral" }: StatusPillProps) {
  return (
    <span
      className={`inline-flex min-h-7 items-center rounded-full border px-2.5 py-1 text-xs font-medium ${toneClasses[tone]}`}
    >
      {children}
    </span>
  );
}
