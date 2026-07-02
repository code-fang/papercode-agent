import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    llm_provider: str
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_chat_model: str

    embedding_provider: str
    reranker_provider: str
    reranker_model: str
    vector_store: str
    vector_db_dir: Path
    vector_collection_name: str

    langsmith_tracing: bool
    langsmith_project: str

    use_llm: bool


def load_settings() -> Settings:
    """Load application settings from .env and environment variables."""
    load_dotenv()

    return Settings(
        llm_provider=os.getenv("PAPERCODE_LLM_PROVIDER", "deepseek"),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        deepseek_base_url=os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com",
        ),
        deepseek_chat_model=os.getenv(
            "DEEPSEEK_CHAT_MODEL",
            "deepseek-v4-flash",
        ),
        embedding_provider=os.getenv(
            "PAPERCODE_EMBEDDING_PROVIDER",
            "local_hashing",
        ),
        reranker_provider=os.getenv("PAPERCODE_RERANKER_PROVIDER", "none"),
        reranker_model=os.getenv(
            "PAPERCODE_RERANKER_MODEL",
            "Qwen/Qwen3-Reranker-0.6B",
        ),
        vector_store=os.getenv("PAPERCODE_VECTOR_STORE", "in_memory"),
        vector_db_dir=Path(
            os.getenv(
                "PAPERCODE_VECTOR_DB_DIR",
                "data/indexes/chroma",
            )
        ),
        vector_collection_name=os.getenv(
            "PAPERCODE_VECTOR_COLLECTION_NAME",
            "papercode_documents",
        ),
        langsmith_tracing=_env_to_bool(os.getenv("LANGSMITH_TRACING", "false")),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "papercode-agent"),
        use_llm=_env_to_bool(os.getenv("PAPERCODE_USE_LLM", "false")),
    )


def _env_to_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}
