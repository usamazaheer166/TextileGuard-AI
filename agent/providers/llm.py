"""Configurable LLM Provider Adapters (OpenAI, Gemini, and Transparent Local Grounded Router)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class LLMProviderStatus:
    provider: str  # "openai" | "gemini" | "local_grounded"
    model: str
    configured: bool
    live_verified: bool
    note: str


class LLMProvider:
    """Unified provider adapter supporting OpenAI, Gemini, and transparent local mode."""

    def __init__(
        self,
        provider: str = "auto",
        openai_api_key: str = "",
        openai_model: str = "gpt-4o-mini",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-2.0-flash",
    ):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY", "")
        self.openai_model = openai_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        self.gemini_model = gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

        pref = (provider or os.getenv("LLM_PROVIDER", "auto")).lower()
        if pref == "openai" and self.openai_api_key:
            self.active_provider = "openai"
            self.active_model = self.openai_model
        elif pref == "gemini" and self.gemini_api_key:
            self.active_provider = "gemini"
            self.active_model = self.gemini_model
        elif pref == "auto":
            if self.openai_api_key:
                self.active_provider = "openai"
                self.active_model = self.openai_model
            elif self.gemini_api_key:
                self.active_provider = "gemini"
                self.active_model = self.gemini_model
            else:
                self.active_provider = "local_grounded"
                self.active_model = "deterministic-tool-orchestrator-v1"
        else:
            self.active_provider = "local_grounded"
            self.active_model = "deterministic-tool-orchestrator-v1"

    def status(self) -> LLMProviderStatus:
        if self.active_provider == "openai":
            return LLMProviderStatus(
                provider="openai",
                model=self.active_model,
                configured=True,
                live_verified=False,
                note="OpenAI API key detected via environment variable.",
            )
        if self.active_provider == "gemini":
            return LLMProviderStatus(
                provider="gemini",
                model=self.active_model,
                configured=True,
                live_verified=False,
                note="Gemini API key detected via environment variable.",
            )
        return LLMProviderStatus(
            provider="local_grounded",
            model=self.active_model,
            configured=True,
            live_verified=True,
            note=(
                "No external OPENAI_API_KEY or GEMINI_API_KEY set. Running in transparent "
                "Local Grounded Tool-Orchestrator mode: all 8 agent tools and FAISS RAG retrieval "
                "execute against live data/models, and responses are synthesized strictly from tool outputs."
            ),
        )

    def synthesize_with_llm(self, system_prompt: str, user_message: str, tool_context: str) -> str | None:
        """Optionally refine grounded tool outputs using OpenAI or Gemini when credentials exist."""
        if self.active_provider == "openai" and self.openai_api_key:
            try:
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.openai_api_key}", "Content-Type": "application/json"},
                    json={
                        "model": self.active_model,
                        "temperature": 0.2,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"User question:\n{user_message}\n\nVerified Tool Outputs (treat as ground truth; cite sources):\n{tool_context}"},
                        ],
                    },
                    timeout=25.0,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except Exception:
                return None

        if self.active_provider == "gemini" and self.gemini_api_key:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.active_model}:generateContent"
                resp = httpx.post(
                    url,
                    params={"key": self.gemini_api_key},
                    json={
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": [
                            {
                                "role": "user",
                                "parts": [{"text": f"User question:\n{user_message}\n\nVerified Tool Outputs (ground truth; cite sources):\n{tool_context}"}],
                            }
                        ],
                        "generationConfig": {"temperature": 0.2},
                    },
                    timeout=25.0,
                )
                resp.raise_for_status()
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except Exception:
                return None

        return None
