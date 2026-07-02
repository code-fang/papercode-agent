import type {
  ChatResponse,
  ProjectFile,
  ProjectIndexResponse,
  SettingsResponse,
} from "../types";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") ??
  "http://127.0.0.1:8000";

async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...options.headers,
    },
    ...options,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }

  return response.json() as Promise<T>;
}

export async function getHealth(): Promise<{ status: string }> {
  return request<{ status: string }>("/health");
}

export async function getSettings(): Promise<SettingsResponse> {
  return request<SettingsResponse>("/settings");
}

export async function listProjectFiles(
  projectPath: string,
): Promise<ProjectFile[]> {
  const response = await request<{ files: ProjectFile[] }>("/projects/files", {
    method: "POST",
    body: JSON.stringify({ project_path: projectPath }),
  });

  return response.files;
}

export async function indexProject(payload: {
  projectPath?: string;
  pdfPath?: string;
  persist: boolean;
  collectionName?: string;
}): Promise<ProjectIndexResponse> {
  return request<ProjectIndexResponse>("/projects/index", {
    method: "POST",
    body: JSON.stringify({
      project_path: payload.projectPath || null,
      pdf_path: payload.pdfPath || null,
      persist: payload.persist,
      collection_name: payload.collectionName || null,
    }),
  });
}

export async function askAgent(payload: {
  question: string;
  projectPath?: string;
  pdfPath?: string;
  topK: number;
  useLlm: boolean;
}): Promise<ChatResponse> {
  return request<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify({
      question: payload.question,
      project_path: payload.projectPath || null,
      pdf_path: payload.pdfPath || null,
      top_k: payload.topK,
      use_llm: payload.useLlm,
    }),
  });
}
