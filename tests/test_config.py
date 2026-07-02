from papercode_agent.config import load_settings


def test_load_settings_uses_defaults(monkeypatch) -> None:
    monkeypatch.delenv("PAPERCODE_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("PAPERCODE_USE_LLM", raising=False)
    monkeypatch.delenv("PAPERCODE_VECTOR_COLLECTION_NAME", raising=False)
    monkeypatch.delenv("PAPERCODE_RERANKER_PROVIDER", raising=False)
    monkeypatch.delenv("PAPERCODE_RERANKER_MODEL", raising=False)
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)

    settings = load_settings()

    assert settings.llm_provider == "deepseek"
    assert settings.deepseek_base_url == "https://api.deepseek.com"
    assert settings.deepseek_chat_model == "deepseek-v4-flash"
    assert settings.embedding_provider == "local_hashing"
    assert settings.reranker_provider == "none"
    assert settings.reranker_model == "Qwen/Qwen3-Reranker-0.6B"
    assert settings.vector_collection_name == "papercode_documents"
    assert settings.langsmith_tracing is False
    assert settings.langsmith_project == "papercode-agent"
    assert settings.use_llm is False


def test_load_settings_reads_environment(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("PAPERCODE_USE_LLM", "true")
    monkeypatch.setenv("PAPERCODE_VECTOR_COLLECTION_NAME", "test_collection")
    monkeypatch.setenv("PAPERCODE_RERANKER_PROVIDER", "qwen3_local")
    monkeypatch.setenv("PAPERCODE_RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_PROJECT", "paper-demo")

    settings = load_settings()

    assert settings.deepseek_api_key == "test-key"
    assert settings.vector_collection_name == "test_collection"
    assert settings.reranker_provider == "qwen3_local"
    assert settings.reranker_model == "Qwen/Qwen3-Reranker-0.6B"
    assert settings.langsmith_tracing is True
    assert settings.langsmith_project == "paper-demo"
    assert settings.use_llm is True
