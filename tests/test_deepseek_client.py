import pytest

from papercode_agent.config import Settings
from papercode_agent.llm.deepseek_client import ChatMessage, DeepSeekClient


def _settings(use_llm: bool, api_key: str = "") -> Settings:
    return Settings(
        llm_provider="deepseek",
        deepseek_api_key=api_key,
        deepseek_base_url="https://api.deepseek.com",
        deepseek_chat_model="deepseek-v4-flash",
        embedding_provider="local_hashing",
        reranker_provider="none",
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        vector_store="in_memory",
        vector_db_dir="data/indexes/chroma",
        vector_collection_name="papercode_documents",
        langsmith_tracing=False,
        langsmith_project="papercode-agent",
        use_llm=use_llm,
    )


def test_deepseek_client_returns_disabled_response_when_llm_is_off() -> None:
    client = DeepSeekClient(settings=_settings(use_llm=False))

    response = client.generate(
        [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="什么是 graph pooling？"),
        ]
    )

    assert "LLM 调用当前已关闭" in response
    assert "graph pooling" in response


def test_deepseek_client_requires_api_key_when_llm_is_on() -> None:
    client = DeepSeekClient(settings=_settings(use_llm=True, api_key=""))

    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        client.generate([ChatMessage(role="user", content="hello")])
