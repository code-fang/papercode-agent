export type SourceType = "paper" | "code" | "doc" | "log" | "result" | "config";

export type ProjectFile = {
  path: string;
  file_type: string;
};

export type SettingsResponse = {
  llm_provider: string;
  deepseek_chat_model: string;
  deepseek_api_key_configured: boolean;
  embedding_provider: string;
  reranker_provider: string;
  vector_store: string;
  vector_collection_name: string;
  langsmith_tracing: boolean;
  langsmith_project: string;
  use_llm: boolean;
};

export type Evidence = {
  source_type?: SourceType | string;
  source_id?: string;
  paper_id?: string;
  title?: string;
  page?: number;
  chunk_id?: string;
  file_path?: string;
  symbol_name?: string;
  symbol_type?: string;
  start_line?: number;
  end_line?: number;
  line_start?: number;
  line_end?: number;
  text?: string;
  score?: number;
};

export type ChatResponse = {
  answer: string;
  question_type: string;
  plan: string[];
  evidence: Evidence[];
  verification: {
    is_supported?: boolean;
    confidence?: number;
    missing_evidence?: string[];
    need_more_evidence?: boolean;
  };
  search_query?: string | null;
  retry_count: number;
  use_llm: boolean;
};

export type ProjectIndexResponse = {
  total_files: number;
  file_type_counts: Record<string, number>;
  paper_chunks: number;
  code_chunks: number;
  doc_chunks: number;
  log_chunks: number;
  indexed_sources: string[];
  persisted_vectors: number;
  manifest_path?: string | null;
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: ChatResponse;
};
