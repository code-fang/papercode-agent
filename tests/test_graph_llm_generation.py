from pathlib import Path

from papercode_agent.config import Settings
from papercode_agent.graph import nodes
from papercode_agent.graph.nodes import generate_answer


def _settings(use_llm: bool) -> Settings:
    return Settings(
        llm_provider="deepseek",
        deepseek_api_key="test-key",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_chat_model="deepseek-v4-flash",
        embedding_provider="local_hashing",
        reranker_provider="none",
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        vector_store="in_memory",
        vector_db_dir=Path("data/indexes/chroma"),
        vector_collection_name="papercode_documents",
        langsmith_tracing=False,
        langsmith_project="papercode-agent",
        use_llm=use_llm,
    )


def test_generate_answer_uses_llm_generator_when_enabled(monkeypatch) -> None:
    class FakeLLMAnswerGenerator:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def generate_code_answer(self, query, code_results):
            assert query == "GraphCNN class"
            assert code_results[0].chunk.symbol_name == "GraphCNN"
            return "LLM graph answer"

    monkeypatch.setattr(nodes, "load_settings", lambda: _settings(use_llm=True))
    monkeypatch.setattr(nodes, "LLMAnswerGenerator", FakeLLMAnswerGenerator)

    state = generate_answer(
        {
            "question_type": "code_question",
            "user_question": "GraphCNN class",
            "merged_evidence": [
                {
                    "source_type": "code",
                    "file_path": "models/graphcnn.py",
                    "symbol_name": "GraphCNN",
                    "symbol_type": "class",
                    "start_line": 1,
                    "end_line": 10,
                    "text": "class GraphCNN: pass",
                    "score": 1.0,
                }
            ],
        }
    )

    assert state["final_answer"] == "LLM graph answer"


def test_generate_answer_allows_state_to_override_llm_setting(monkeypatch) -> None:
    class FakeLLMAnswerGenerator:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def generate_code_answer(self, query, code_results):
            return "LLM override answer"

    monkeypatch.setattr(nodes, "load_settings", lambda: _settings(use_llm=False))
    monkeypatch.setattr(nodes, "LLMAnswerGenerator", FakeLLMAnswerGenerator)

    state = generate_answer(
        {
            "question_type": "code_question",
            "user_question": "GraphCNN class",
            "use_llm": True,
            "merged_evidence": [
                {
                    "source_type": "code",
                    "file_path": "models/graphcnn.py",
                    "symbol_name": "GraphCNN",
                    "symbol_type": "class",
                    "start_line": 1,
                    "end_line": 10,
                    "text": "class GraphCNN: pass",
                    "score": 1.0,
                }
            ],
        }
    )

    assert state["final_answer"] == "LLM override answer"


def test_generate_answer_uses_template_generator_when_llm_disabled(monkeypatch) -> None:
    monkeypatch.setattr(nodes, "load_settings", lambda: _settings(use_llm=False))

    state = generate_answer(
        {
            "question_type": "code_question",
            "user_question": "GraphCNN class",
            "merged_evidence": [
                {
                    "source_type": "code",
                    "file_path": "models/graphcnn.py",
                    "symbol_name": "GraphCNN",
                    "symbol_type": "class",
                    "start_line": 1,
                    "end_line": 10,
                    "text": "class GraphCNN: pass",
                    "score": 1.0,
                }
            ],
        }
    )

    assert "LLM graph answer" not in state["final_answer"]
    assert "GraphCNN" in state["final_answer"]
