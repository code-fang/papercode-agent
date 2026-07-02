import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#111827",
        paper: "#fbfaf7",
        rule: "#ded8ce",
        graphite: "#334155",
        scholar: "#1f4e79",
        citation: "#2f6f5e",
        margin: "#f2eee7",
      },
      fontFamily: {
        sans: [
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "Segoe UI",
          "sans-serif",
        ],
        mono: ["JetBrains Mono", "Consolas", "ui-monospace", "monospace"],
      },
      boxShadow: {
        pane: "0 16px 40px rgba(17, 24, 39, 0.06)",
      },
    },
  },
  plugins: [],
} satisfies Config;
