import type { ChatMessage, Evidence, ProjectFile } from "../types";

export const demoFiles: ProjectFile[] = [
  { path: "HOWPOWERFULAREGRAPHNEURALNETWORKS.pdf", file_type: "paper" },
  { path: "models/graphcnn.py", file_type: "code" },
  { path: "models/mlp.py", file_type: "code" },
  { path: "main.py", file_type: "code" },
  { path: "README.md", file_type: "doc" },
  { path: "requirements.txt", file_type: "config" },
  { path: "dataset.zip", file_type: "archive" },
];

export const demoEvidence: Evidence[] = [
  {
    source_type: "paper",
    paper_id: "HOWPOWERFULAREGRAPHNEURALNETWORKS",
    page: 8,
    chunk_id: "p8_c1",
    score: 1,
    text: "Graph pooling 将节点表示聚合为图级表示，用于后续图分类或预测任务。",
  },
  {
    source_type: "code",
    file_path: "models/graphcnn.py",
    symbol_name: "__preprocess_graphpool",
    symbol_type: "function",
    start_line: 111,
    end_line: 136,
    score: 0.92,
    text: "create sum or average pooling sparse matrix over entire nodes in each graph",
  },
];

export const initialMessages: ChatMessage[] = [
  {
    id: "welcome",
    role: "assistant",
    content:
      "请加载论文和源码项目，然后询问论文概念在代码中的实现位置。我会把回答和证据分开展示。",
  },
];
