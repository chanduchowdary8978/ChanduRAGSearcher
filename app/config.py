
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False
    )

    # =====================================================
    # APPLICATION
    # =====================================================

    app_name: str = "ChanduRAGSearcher"
    app_env: str = "development"

    # =====================================================
    # NVIDIA NEMOTRON - PRIMARY LLM
    # =====================================================

    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_chat_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nvidia_timeout: int = 150

    # =====================================================
    # OPENAI - FALLBACK LLM
    # =====================================================

    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_timeout: int = 60

    # =====================================================
    # OPENAI - EMBEDDINGS
    # =====================================================

    embedding_provider: str = "openai"
    openai_embedding_model: str = "text-embedding-3-small"
    embed_dim: int = 1536

    # =====================================================
    # QDRANT CLOUD - VECTOR DATABASE
    # =====================================================

    vector_db: str = "qdrant"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "chanduragsearcher"
    qdrant_distance: str = "Cosine"

    # =====================================================
    # AWS S3 - DOCUMENT STORAGE ONLY
    # =====================================================

    storage_provider: str = "s3"
    aws_region: str = "ap-southeast-2"
    aws_s3_bucket: str = ""
    aws_s3_prefix: str = "chanduragsearcher/documents/"
    aws_profile: str = ""

    # =====================================================
    # POSTGRESQL - APPLICATION DATABASE
    # =====================================================

    database_url: str = ""

    # =====================================================
    # RAG CONFIGURATION
    # =====================================================

    max_upload_bytes: int = 100 * 1024 * 1024
    min_relevance: float = 0.25

    # =====================================================
    # LANGGRAPH - AGENT WORKFLOW
    # =====================================================

    hitl_enabled: bool = True
    memory_turns: int = 6

    # =====================================================
    # GLASSFLOW RIUS - OBSERVABILITY
    # =====================================================

    rius_api_key: str = ""
    rius_service_name: str = "chanduragsearcher"
    rius_disabled: bool = False
    rius_capture_content: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# Convenient shared settings instance
Configsettings = get_settings()

