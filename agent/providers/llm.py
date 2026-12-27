"""Configurable LLM Provider Adapters (Gemini Native Tool Calling, OpenAI, and Local Grounded Router)."""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

GEMINI_FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.8-flash",
    "gemini-flash-latest",
]


@dataclass
class LLMProviderStatus:
    provider: str  # "gemini" | "openai" | "local_grounded"
    model: str
    configured: bool
    live_verified: bool
    reasoning_mode: str  # "gemini_native_function_calling" | "openai_grounded_synthesis" | "local_deterministic_orchestrator"
    note: str
    key_masked: str | None = None
    last_error: str | None = None


def mask_api_key(key: str) -> str | None:
    k = (key or "").strip()
    if len(k) < 10:
        return None
    return f"{k[:6]}...{k[-4:]}"


class LLMProvider:
    """Unified provider adapter supporting Gemini Native Function Calling, OpenAI, and local grounded mode."""

    def __init__(
        self,
        provider: str = "auto",
        openai_api_key: str = "",
        openai_model: str = "gpt-4o-mini",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-3.5-flash-lite",
    ):
        self.openai_api_key = (openai_api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        self.openai_model = (openai_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")).strip()
        self.gemini_api_key = (gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self.gemini_model = (gemini_model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
        self.last_error: str | None = None
        self.live_verified: bool = False

        pref = (provider or os.getenv("LLM_PROVIDER", "auto")).lower().strip()
        if pref == "gemini" and self.gemini_api_key:
            self.active_provider = "gemini"
            self.active_model = self.gemini_model
        elif pref == "openai" and self.openai_api_key:
            self.active_provider = "openai"
            self.active_model = self.openai_model
        elif pref == "auto":
            # Prefer Gemini when configured since it supports native multi-turn ReAct tool calling + multimodal vision
            if self.gemini_api_key:
                self.active_provider = "gemini"
                self.active_model = self.gemini_model
            elif self.openai_api_key:
                self.active_provider = "openai"
                self.active_model = self.openai_model
            else:
                self.active_provider = "local_grounded"
                self.active_model = "deterministic-tool-orchestrator-v2"
        else:
            self.active_provider = "local_grounded"
            self.active_model = "deterministic-tool-orchestrator-v2"

    def status(self) -> LLMProviderStatus:
        if self.active_provider == "gemini":
            return LLMProviderStatus(
                provider="gemini",
                model=self.active_model,
                configured=True,
                live_verified=self.live_verified,
                reasoning_mode="gemini_native_function_calling",
                note=(
                    "Google Gemini native multi-turn function calling + multimodal vision active. "
                    "Gemini autonomously plans and chains all 8 live TextileGuard AI tools & FAISS RAG."
                ),
                key_masked=mask_api_key(self.gemini_api_key),
                last_error=self.last_error,
            )
        if self.active_provider == "openai":
            return LLMProviderStatus(
                provider="openai",
                model=self.active_model,
                configured=True,
                live_verified=self.live_verified,
                reasoning_mode="openai_grounded_synthesis",
                note="OpenAI API key configured via environment variable.",
                key_masked=mask_api_key(self.openai_api_key),
                last_error=self.last_error,
            )
        return LLMProviderStatus(
            provider="local_grounded",
            model=self.active_model,
            configured=True,
            live_verified=True,
            reasoning_mode="local_deterministic_orchestrator",
            note=(
                "No external GEMINI_API_KEY or OPENAI_API_KEY set. Running in transparent "
                "Local Grounded Tool-Orchestrator mode: all 8 agent tools and FAISS RAG retrieval "
                "execute live against real models/data."
            ),
            key_masked=None,
            last_error=self.last_error,
        )

    def _gemini_candidate_models(self) -> list[str]:
        models = [self.active_model]
        for m in GEMINI_FALLBACK_MODELS:
            if m not in models:
                models.append(m)
        return models

    def verify_connection(self) -> dict[str, Any]:
        """Run a real lightweight ping against the active LLM provider without exposing keys."""
        if self.active_provider == "local_grounded":
            return {
                "ok": True,
                "provider": "local_grounded",
                "model": self.active_model,
                "latency_ms": 0.0,
                "message": "Local Grounded Tool-Orchestrator is active (no external API key configured).",
            }

        if self.active_provider == "gemini":
            last_err = "Unknown Gemini error"
            for model_name in self._gemini_candidate_models():
                t0 = time.perf_counter()
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                    resp = httpx.post(
                        url,
                        headers={"x-goog-api-key": self.gemini_api_key, "Content-Type": "application/json"},
                        json={
                            "contents": [{"role": "user", "parts": [{"text": "Reply with exactly: OK"}]}],
                            "generationConfig": {"maxOutputTokens": 12, "temperature": 0.0},
                        },
                        timeout=15.0,
                    )
                    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                    if resp.status_code in (404, 429, 503):
                        last_err = f"Model {model_name} unavailable ({resp.status_code})"
                        continue
                    if resp.status_code != 200:
                        detail = ""
                        try:
                            detail = resp.json().get("error", {}).get("message", resp.text[:220])
                        except Exception:
                            detail = resp.text[:220]
                        self.live_verified = False
                        self.last_error = f"HTTP {resp.status_code}: {detail}"
                        return {
                            "ok": False,
                            "provider": "gemini",
                            "model": model_name,
                            "latency_ms": latency_ms,
                            "message": self.last_error,
                        }
                    self.active_model = model_name
                    self.live_verified = True
                    self.last_error = None
                    return {
                        "ok": True,
                        "provider": "gemini",
                        "model": model_name,
                        "latency_ms": latency_ms,
                        "message": f"Connected live to Google Gemini ({model_name}) in {latency_ms} ms.",
                    }
                except Exception as e:
                    last_err = str(e)
            self.live_verified = False
            self.last_error = last_err
            return {"ok": False, "provider": "gemini", "model": self.active_model, "latency_ms": 0.0, "message": last_err}

        if self.active_provider == "openai":
            t0 = time.perf_counter()
            try:
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.openai_api_key}", "Content-Type": "application/json"},
                    json={"model": self.active_model, "max_tokens": 8, "messages": [{"role": "user", "content": "Reply OK"}]},
                    timeout=15.0,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                resp.raise_for_status()
                self.live_verified = True
                self.last_error = None
                return {
                    "ok": True,
                    "provider": "openai",
                    "model": self.active_model,
                    "latency_ms": latency_ms,
                    "message": f"Connected live to OpenAI ({self.active_model}) in {latency_ms} ms.",
                }
            except Exception as e:
                self.live_verified = False
                self.last_error = str(e)
                return {"ok": False, "provider": "openai", "model": self.active_model, "latency_ms": 0.0, "message": str(e)}

        return {"ok": False, "provider": self.active_provider, "model": self.active_model, "latency_ms": 0.0, "message": "Unsupported provider."}

    def run_gemini_tool_loop(
        self,
        *,
        system_prompt: str,
        user_message: str,
        history: list[dict[str, str]],
        function_declarations: list[dict[str, Any]],
        execute_tool: Callable[[str, dict[str, Any], int], dict[str, Any]],
        attached_image_bytes: bytes | None = None,
        pre_executed_context: dict[str, Any] | None = None,
        max_steps: int = 4,
    ) -> tuple[str | None, int, str | None]:
        """Run a genuine multi-step Gemini Native Function Calling (ReAct) loop.

        Returns:
            (reply_text_or_None, reasoning_steps_used, error_message_or_None)
        """
        if self.active_provider != "gemini" or not self.gemini_api_key:
            return None, 0, "Gemini provider not active."

        contents: list[dict[str, Any]] = []
        # 1. Replay recent conversation history for true multi-turn memory
        for turn in history[-8:]:
            role = "model" if turn.get("role") == "assistant" else "user"
            text = (turn.get("content") or "").strip()
            if text:
                contents.append({"role": role, "parts": [{"text": text[:3000]}]})

        # 2. Construct current user turn (with optional multimodal fabric image + pre-executed YOLO11s output)
        user_parts: list[dict[str, Any]] = []
        if attached_image_bytes:
            # Cap inline image to avoid giant payloads (resize if > 1.5 MB)
            img_bytes = attached_image_bytes
            mime = "image/jpeg"
            if len(img_bytes) > 1_500_000:
                try:
                    import io
                    from PIL import Image
                    with Image.open(io.BytesIO(img_bytes)) as im:
                        im = im.convert("RGB")
                        im.thumbnail((1024, 1024))
                        buf = io.BytesIO()
                        im.save(buf, format="JPEG", quality=82)
                        img_bytes = buf.getvalue()
                except Exception:
                    pass
            user_parts.append({
                "inlineData": {
                    "mimeType": mime,
                    "data": base64.b64encode(img_bytes).decode("ascii"),
                }
            })

        prompt_text = user_message
        if pre_executed_context:
            prompt_text += (
                "\n\n[PRE-EXECUTED LIVE YOLO11s (800px) INSPECTION RESULT — TREAT AS VERIFIED GROUND TRUTH]\n"
                + json.dumps(pre_executed_context, default=str)[:5500]
                + "\nYou may also call `search_textile_knowledge` or `generate_report` if helpful to explain causes or provide a downloadable report."
            )
        user_parts.append({"text": prompt_text})
        contents.append({"role": "user", "parts": user_parts})

        # 3. Pick a working Gemini model and execute the ReAct tool-calling loop
        chosen_model: str | None = None
        steps_used = 0

        for step in range(1, max_steps + 1):
            steps_used = step
            payload: dict[str, Any] = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {
                    "temperature": 0.25,
                    "maxOutputTokens": 1800,
                },
            }
            # Allow function calls on steps 1..(max_steps-1); force synthesis on final step
            if function_declarations and step < max_steps:
                payload["tools"] = [{"functionDeclarations": function_declarations}]
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}

            resp_json = None
            models_to_try = [chosen_model] if chosen_model else self._gemini_candidate_models()
            last_err = None
            for model_name in models_to_try:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                    r = httpx.post(
                        url,
                        headers={"x-goog-api-key": self.gemini_api_key, "Content-Type": "application/json"},
                        json=payload,
                        timeout=22.0,
                    )
                    if r.status_code in (404, 429, 503):
                        last_err = f"Model {model_name} unavailable ({r.status_code})"
                        continue
                    if r.status_code != 200:
                        try:
                            detail = r.json().get("error", {}).get("message", r.text[:240])
                        except Exception:
                            detail = r.text[:240]
                        last_err = f"Gemini HTTP {r.status_code}: {detail}"
                        self.last_error = last_err
                        return None, steps_used, last_err
                    resp_json = r.json()
                    chosen_model = model_name
                    self.active_model = model_name
                    self.live_verified = True
                    self.last_error = None
                    break
                except Exception as e:
                    last_err = str(e)
            if resp_json is None:
                self.last_error = last_err
                return None, steps_used, last_err

            candidates = resp_json.get("candidates") or []
            if not candidates:
                return None, steps_used, "Gemini returned no candidates."

            model_content = candidates[0].get("content") or {}
            parts = model_content.get("parts") or []

            fn_calls = [p["functionCall"] for p in parts if isinstance(p, dict) and "functionCall" in p]
            text_parts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]

            if fn_calls:
                # Append model's tool-call turn verbatim (preserves thoughtSignature if Gemini 2.5 emits one)
                contents.append({"role": "model", "parts": parts})
                fn_response_parts = []
                for fc in fn_calls:
                    t_name = str(fc.get("name", ""))
                    t_args = fc.get("args") or {}
                    if not isinstance(t_args, dict):
                        t_args = {}
                    tool_result = execute_tool(t_name, t_args, step)
                    # Keep tool response compact enough for Gemini context
                    compact_str = json.dumps(tool_result, default=str)
                    if len(compact_str) > 6000:
                        compact_result: dict[str, Any] = {
                            "_summary": tool_result.get("_summary", "Executed."),
                            "truncated_preview": compact_str[:5800],
                        }
                    else:
                        compact_result = json.loads(compact_str)
                    fn_response_parts.append({
                        "functionResponse": {
                            "name": t_name,
                            "response": {"result": compact_result},
                        }
                    })
                contents.append({"role": "user", "parts": fn_response_parts})
                continue

            final_text = "\n".join(t.strip() for t in text_parts if t.strip()).strip()
            if final_text:
                return final_text, steps_used, None
            break

        return None, steps_used, "Gemini ended without final text."

    def synthesize_with_llm(self, system_prompt: str, user_message: str, tool_context: str) -> str | None:
        """Optionally refine grounded tool outputs using OpenAI (or Gemini fallback)."""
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
                            {
                                "role": "user",
                                "content": f"User question:\n{user_message}\n\nVerified Tool Outputs (treat as ground truth; cite sources):\n{tool_context}",
                            },
                        ],
                    },
                    timeout=25.0,
                )
                resp.raise_for_status()
                self.live_verified = True
                self.last_error = None
                return resp.json()["choices"][0]["message"]["content"]
            except Exception as e:
                self.last_error = str(e)
                return None

        return None
