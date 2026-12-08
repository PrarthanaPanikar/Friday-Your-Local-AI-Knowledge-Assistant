"""Friday backend configuration.

Loads settings from environment variables (and an optional .env file) via
pydantic-settings.  Every Ollama value is overrideable â€” nothing is hardcoded
in the service itself.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Backend settings, populated from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # â”€â”€ Ollama â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3:1.7b"
    # Seconds to wait for a generation to complete.
    ollama_timeout: float = 180.0
    # Maximum tokens the model may generate.  Must be generous: qwen3 is a
    # thinking model and low values truncate the answer into the thinking
    # phase, leaving data["response"] empty.
    ollama_num_predict: int = 1024
    ollama_temperature: float = 0.2

    # â”€â”€ Generation prompt â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Soft character cap for the RAG context block passed to the model.
    max_context_chars: int = 4000


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (created once per process)."""
    return Settings()
