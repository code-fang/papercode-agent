from fastapi.testclient import TestClient

from papercode_agent.api.app import app


def test_settings_api_returns_safe_runtime_settings(monkeypatch) -> None:
    monkeypatch.setenv("PAPERCODE_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_CHAT_MODEL", "deepseek-v4-flash")
    monkeypatch.setenv("PAPERCODE_USE_LLM", "true")

    client = TestClient(app)

    response = client.get("/settings")

    assert response.status_code == 200

    payload = response.json()

    assert payload["llm_provider"] == "deepseek"
    assert payload["deepseek_base_url"] == "https://api.deepseek.com"
    assert payload["deepseek_chat_model"] == "deepseek-v4-flash"
    assert payload["deepseek_api_key_configured"] is True
    assert payload["use_llm"] is True
    assert "deepseek_api_key" not in payload
