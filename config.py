"""Application configuration, read from environment variables, .env or Streamlit secrets."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent
APP_VERSION = "1.0.0"

# USD per million tokens. Override with MODEL_PRICING_JSON when prices change.
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "claude-opus-5-6": {"input": 4.0, "output": 20.0, "cache_write": 5.0, "cache_read": 0.20},
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"), env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    # Claude
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-6"
    anthropic_effort: str = "medium"
    anthropic_max_tokens: int = 32000
    anthropic_timeout_seconds: float = 900.0
    anthropic_refusal_fallback: bool = True
    model_pricing_json: str = ""
    llm_cache_enabled: bool = True

    # Storage
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'researchagent.db').as_posix()}"
    checkpoint_path: str = str(BASE_DIR / "data" / "checkpoints.db")

    # Application
    app_password: SecretStr | None = None
    app_secret_key: SecretStr | None = None
    dashboard_url: str = "http://localhost:8501"
    download_link_hours: int = 168
    max_upload_mb: int = 50
    log_level: str = "INFO"

    # Notifications
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_security: str = "starttls"
    smtp_sender: str | None = None
    notification_email: str | None = None

    # Academic services (all optional)
    academic_contact_email: str | None = None
    openalex_api_key: SecretStr | None = None
    semantic_scholar_api_key: SecretStr | None = None
    ncbi_api_key: SecretStr | None = None

    # Workflow
    min_relevant_papers: int = 8
    max_papers: int = 30
    max_fulltext_downloads: int = 5
    max_literature_rounds: int = 2
    agent_max_attempts: int = 3
    agent_retry_base_seconds: float = 5.0

    # Worker
    worker_poll_seconds: float = 2.0
    job_lease_seconds: int = 120
    scheduler_interval_seconds: float = 30.0
    delivery_interval_seconds: float = 3.0

    @field_validator("anthropic_effort")
    @classmethod
    def _effort(cls, value: str) -> str:
        if value not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError("ANTHROPIC_EFFORT must be low, medium, high, xhigh or max")
        return value

    @field_validator("smtp_security")
    @classmethod
    def _security(cls, value: str) -> str:
        if value not in {"starttls", "ssl"}:
            raise ValueError("SMTP_SECURITY must be starttls or ssl")
        return value

    @field_validator("database_url")
    @classmethod
    def _database_url(cls, value: str) -> str:
        # Hosting providers hand out postgres:// URLs; SQLAlchemy needs the driver name.
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix):]
        return value

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def pricing(self) -> dict[str, dict[str, float]]:
        table = dict(DEFAULT_PRICING)
        if self.model_pricing_json:
            table.update(json.loads(self.model_pricing_json))
        return table


def load_streamlit_secrets() -> None:
    """Copy flat Streamlit secrets into the environment. Existing variables win."""
    try:
        import streamlit as st

        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(key.upper(), str(value))
    except Exception:  # no secrets file is the normal local case
        return


@lru_cache
def get_settings() -> Settings:
    return Settings()


def secret(value: SecretStr | None) -> str | None:
    return value.get_secret_value() if value else None
