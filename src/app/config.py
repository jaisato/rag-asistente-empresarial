"""Configuracion centralizada de la aplicacion (12-factor, variables de entorno)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Ajustes de la aplicacion. Prefijo de entorno: RAG_ (p. ej. RAG_LLM_BACKEND)."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    app_name: str = "rag-asistente-empresarial"
    environment: str = "dev"
    log_level: str = "INFO"

    # --- Embeddings ---
    # "hashing": determinista y sin dependencias (tests/offline).
    # "fastembed": modelo ONNX multilingue real (produccion).
    embedding_backend: str = "hashing"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384

    # --- Vector store ---
    # "memory": busqueda en memoria (tests/desarrollo). "qdrant": produccion.
    vector_backend: str = "memory"
    qdrant_url: str = "http://qdrant:6333"
    collection: str = "conocimiento"

    # --- LLM ---
    # "extractive": sintesis extractiva sin LLM externo (demo/tests).
    # "ollama": modelo local via Ollama. "openai": API compatible OpenAI.
    llm_backend: str = "extractive"
    ollama_url: str = "http://ollama:11434"
    ollama_model: str = "llama3.2:3b"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_timeout_s: float = 60.0

    # --- Parametros RAG y Seguridad ---
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    max_upload_mb: int = 20
    api_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
