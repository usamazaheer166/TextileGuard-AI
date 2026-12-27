from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger("textileguard.config")
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    app_env: Literal["development", "production", "test"] = "development"
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'data' / 'textileguard.db').as_posix()}"
    secret_key: str = ""
    access_token_minutes: int = Field(120, ge=5, le=1440)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://localhost:8080"
    allow_registration: bool = True
    log_level: str = "INFO"

    storage_backend: Literal["local"] = "local"
    storage_dir: str = str((BACKEND_DIR / "data" / "storage").as_posix())

    model_dir: str = str((PROJECT_ROOT / "models" / "active").as_posix())
    model_backend: Literal["auto", "onnx", "ultralytics"] = "auto"
    model_required: bool | None = None
    default_confidence: float | None = None
    nms_iou: float = Field(0.6, gt=0, lt=1)
    max_concurrent_inferences: int = Field(2, ge=1, le=16)

    knowledge_docs_dir: str = str((PROJECT_ROOT / "knowledge_base" / "documents").as_posix())
    knowledge_index_dir: str = str((PROJECT_ROOT / "knowledge_base" / "index").as_posix())
    reports_dir: str = str((PROJECT_ROOT / "reports").as_posix())

    # Optional External LLM Providers (never hardcoded)
    llm_provider: str = "auto"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    max_upload_mb: int = Field(15, ge=1, le=50)
    max_batch_files: int = Field(25, ge=1, le=100)
    max_image_pixels: int = 40_000_000
    draft_ttl_hours: int = 48
    login_max_attempts: int = 5
    lockout_minutes: int = 15

    admin_email: str = "admin@textileguard.ai"
    admin_password: str = ""

    @model_validator(mode="after")
    def _validate(self):
        if self.database_url.startswith("postgres://"):
            self.database_url = self.database_url.replace("postgres://", "postgresql+psycopg://", 1)
        elif self.database_url.startswith("postgresql://"):
            self.database_url = self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)
        elif self.database_url.startswith("sqlite:///./"):
            rel_db = self.database_url[len("sqlite:///./"):]
            self.database_url = f"sqlite:///{(PROJECT_ROOT / rel_db).resolve().as_posix()}"

        # Anchor relative directory paths to PROJECT_ROOT so launching from backend/ or repo root always works
        for attr in ("model_dir", "storage_dir", "knowledge_docs_dir", "knowledge_index_dir", "reports_dir"):
            raw = getattr(self, attr, "")
            if raw and not Path(raw).is_absolute():
                setattr(self, attr, str((PROJECT_ROOT / raw).resolve().as_posix()))

        if self.app_env == "production":
            if len(self.secret_key) < 32:
                raise ValueError("SECRET_KEY must be >= 32 characters in production.")
        elif not self.secret_key:
            self.secret_key = secrets.token_urlsafe(48)
            log.warning("SECRET_KEY not set: using ephemeral development key.")
        if self.model_required is None:
            self.model_required = self.app_env == "production"
        return self

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
