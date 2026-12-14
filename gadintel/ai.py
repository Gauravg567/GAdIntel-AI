from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import USAGE_REPORT


try:
    from openai import APIConnectionError, OpenAI
except ImportError:
    OpenAI = None
    APIConnectionError = None

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


TRUTHY = {"1", "true", "yes", "on", "y"}


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in TRUTHY


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except Exception:
        return default


MAX_API_ATTEMPTS = max(1, min(400, _env_int("GADINTEL_MAX_API_ATTEMPTS", 400)))
RATE_LIMIT_RPM = 12


class _InvalidModelJSON(ValueError):
    """Provider returned an invalid JSON object; no fabricated repair."""


class _ApiBudgetExhausted(RuntimeError):
    """No request was sent because the local budget was exhausted."""


class _ApiBudget:
    """
    Global hard cap for actual API attempts, including retries.
    Also enforces a sliding-window requests-per-minute limit.
    """

    def __init__(self, max_attempts: int, rpm: int) -> None:
        self.max_attempts = max_attempts
        self.rpm = rpm
        self.used = 0
        self.blocked = False
        self.lock = threading.Lock()
        self.window: deque[float] = deque()

    def remaining(self) -> int:
        with self.lock:
            return 0 if self.blocked else max(0, self.max_attempts - self.used)

    def acquire(self) -> tuple[bool, str | None]:
        with self.lock:
            while True:
                now = time.monotonic()

                while self.window and now - self.window[0] >= 60.0:
                    self.window.popleft()

                if self.blocked:
                    return False, "API attempt budget paused after provider quota/rate-limit response"

                if self.used >= self.max_attempts:
                    return False, "API attempt budget exhausted"

                if len(self.window) < self.rpm:
                    self.used += 1
                    self.window.append(now)
                    return True, None

                sleep_for = 60.0 - (now - self.window[0])
                if sleep_for > 0:
                    time.sleep(sleep_for)


_API_BUDGET = _ApiBudget(MAX_API_ATTEMPTS, RATE_LIMIT_RPM)


DEFAULT_OPENAI_TEXT_MODEL = "gpt-4.1-mini"
DEFAULT_OPENAI_VISION_MODEL = "gpt-4o-mini"

DEFAULT_GEMINI_TEXT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_VISION_MODEL = "gemini-3.5-flash-lite"

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


# Estimated public pricing per 1M tokens.
# Unknown models are priced at zero but still tracked for calls/tokens.
PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-1.5-pro": {"input": 1.25, "output": 5.00},
}


def _load_env() -> None:
    if load_dotenv is not None:
        root = Path(__file__).resolve().parents[2]
        env_file = root / ".env"
        if env_file.exists():
            load_dotenv(env_file)


_load_env()

# Explicitly opt into a dedicated recovery state directory, outside the dataset.
_STATE_DIR = os.getenv("GADINTEL_STATE_DIR", "").strip()
_STATE_PATH = Path(_STATE_DIR) / "ai_state.json" if _STATE_DIR else None


def require_ai() -> bool:
    return _env_flag("GADINTEL_REQUIRE_AI", "0")


def ai_mode() -> str:
    return os.getenv("GADINTEL_AI_MODE", "auto").strip().lower()


def require_vision_success() -> bool:
    """
    If true, any failed vision attempt is a hard policy failure.

    Default behavior:
    - If GADINTEL_REQUIRE_AI=1, require vision success unless explicitly disabled.
    - If GADINTEL_REQUIRE_AI=0, do not require vision success.
    """
    explicit = os.getenv("GADINTEL_REQUIRE_VISION_SUCCESS")
    if explicit is not None and explicit.strip() != "":
        return _env_flag("GADINTEL_REQUIRE_VISION_SUCCESS", "0")

    return require_ai()


@dataclass
class ModelUsage:
    model: str
    provider: str = "openai-compatible"
    calls: int = 0
    failed_calls: int = 0
    vision_calls: int = 0
    vision_failed_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass
class UsageTracker:
    by_model: dict[str, ModelUsage] = field(default_factory=dict)
    provider: str = "unknown"
    base_url: str | None = None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    cache_hits: int = 0

    def set_provider(self, provider: str, base_url: str | None = None) -> None:
        self.provider = provider or "unknown"
        self.base_url = base_url

    def record_cache_hit(self) -> None:
        self.cache_hits += 1
        _persist_state()

    def record_call(
        self,
        model: str,
        usage: Any,
        success: bool = True,
        modality: str = "text",
        provider: str | None = None,
    ) -> None:
        mu = self.by_model.setdefault(
            model,
            ModelUsage(model=model, provider=provider or self.provider or "openai-compatible"),
        )

        if provider:
            mu.provider = provider

        if not success:
            mu.failed_calls += 1
            if modality == "vision":
                mu.vision_failed_calls += 1
        else:
            mu.calls += 1
            if modality == "vision":
                mu.vision_calls += 1

        inp = getattr(usage, "prompt_tokens", None) if usage is not None else None
        out = getattr(usage, "completion_tokens", None) if usage is not None else None
        tot = getattr(usage, "total_tokens", None) if usage is not None else None

        inp = int(inp or 0)
        out = int(out or 0)
        tot = int(tot or (inp + out))

        mu.input_tokens += inp
        mu.output_tokens += out
        mu.total_tokens += tot

        price = PRICING_PER_1M.get(model, {"input": 0.0, "output": 0.0})
        mu.estimated_cost_usd += (inp / 1_000_000.0) * float(price.get("input", 0.0))
        mu.estimated_cost_usd += (out / 1_000_000.0) * float(price.get("output", 0.0))
        _persist_state()

    def totals(self) -> dict[str, float]:
        calls = sum(x.calls for x in self.by_model.values())
        failed = sum(x.failed_calls for x in self.by_model.values())
        vision_calls = sum(x.vision_calls for x in self.by_model.values())
        vision_failed = sum(x.vision_failed_calls for x in self.by_model.values())
        inp = sum(x.input_tokens for x in self.by_model.values())
        out = sum(x.output_tokens for x in self.by_model.values())
        tot = sum(x.total_tokens for x in self.by_model.values())
        cost = sum(x.estimated_cost_usd for x in self.by_model.values())
        return {
            "calls": calls,
            "failed_calls": failed,
            "vision_calls": vision_calls,
            "vision_failed_calls": vision_failed,
            "input_tokens": inp,
            "output_tokens": out,
            "total_tokens": tot,
            "estimated_cost_usd": cost,
            "cache_hits": self.cache_hits,
            "api_attempts_used": _API_BUDGET.used,
            "api_attempt_limit": _API_BUDGET.max_attempts,
        }


    def write_markdown(self, path: Path, request_count: int) -> None:
        totals = self.totals()
        avg_tokens = totals["total_tokens"] / request_count if request_count else 0.0
        avg_cost = totals["estimated_cost_usd"] / request_count if request_count else 0.0

        lines = [
            "# Token Usage and Cost Analysis",
            "",
            f"Generated: {datetime.now(timezone.utc).isoformat()}",
            f"Run started: {self.started_at}",
            f"Requests in run: {request_count}",
            f"Provider: {self.provider}",
            f"Base URL: {self.base_url or 'default provider endpoint'}",
            "",
            "## Overall",
            "",
            f"- Model calls: {int(totals['calls'])}",
            f"- Failed model calls: {int(totals['failed_calls'])}",
            f"- Vision model calls succeeded: {int(totals['vision_calls'])}",
            f"- Vision model calls failed: {int(totals['vision_failed_calls'])}",
            f"- Input tokens: {int(totals['input_tokens'])}",
            f"- Output tokens: {int(totals['output_tokens'])}",
            f"- Total tokens: {int(totals['total_tokens'])}",
            f"- Average tokens per request: {avg_tokens:.2f}",
            f"- Estimated total cost: ${totals['estimated_cost_usd']:.4f}",
            f"- Estimated cost per request: ${avg_cost:.4f}",
            f"- API attempts used: {int(totals['api_attempts_used'])}",
            f"- API attempt limit: {int(totals['api_attempt_limit'])}",
            f"- Cached responses served: {int(totals['cache_hits'])}",
            "",
            "## Per-model breakdown",
            "",
            "| model | provider | calls | failed calls | vision success | vision failed | input tokens | output tokens | total tokens | estimated cost USD |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]

        for mu in sorted(self.by_model.values(), key=lambda x: x.model):
            lines.append(
                f"| {mu.model} | {mu.provider} | {mu.calls} | {mu.failed_calls} | "
                f"{mu.vision_calls} | {mu.vision_failed_calls} | {mu.input_tokens} | "
                f"{mu.output_tokens} | {mu.total_tokens} | {mu.estimated_cost_usd:.4f} |"
            )

        unpriced_models = sorted(set(self.by_model) - set(PRICING_PER_1M))
        if unpriced_models:
            lines.extend(["", "Unpriced models: " + ", ".join(unpriced_models)])

        lines.extend(
            [
                "",
                "## Notes",
                "",
                "- Pricing is estimated from public per-1M-token rates where available.",
                "- Unknown model prices are excluded from the numeric estimate; zero is not proof of zero charges.",
                "- Temperature is fixed at 0 for reproducibility.",
                "- Deterministic allocation logic is independent of model output.",
                "- AI output is sanitized before it can affect evidence refs, comparisons, or creative recommendations.",
                "- A failed vision call is never counted as a successful visual inspection.",
                "- If text fallback is used after a vision failure, it is labeled non-visual.",
                "- If `GADINTEL_REQUIRE_AI=1`, missing credentials fail the run instead of silently falling back.",
                "- If `GADINTEL_REQUIRE_VISION_SUCCESS=1`, any failed vision attempt is a hard policy failure.",
                f"- API attempts are capped at {MAX_API_ATTEMPTS} for this recovery state (per process if persistence is disabled).",
                "- Failed requests and malformed responses remain recorded, even if a retry succeeds.",
                "- Persisted usage includes earlier attempts in the same recovery state; it excludes older runs without saved usage.",
                "- A provider quota/rate-limit response pauses new requests for the process.",
                "- Hidden SDK retries are disabled; cached responses consume no API attempts.",
                "- Failed requests without provider usage metadata have unknown token usage.",
            ]
        )

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


USAGE = UsageTracker()


def get_usage_tracker() -> UsageTracker:
    return USAGE


@dataclass
class AIResult:
    data: dict[str, Any] | None
    ok: bool
    model: str
    modality: str  # text | vision | none
    visual_inspection: bool
    fallback: bool = False
    error: str | None = None
    provider: str = "unknown"


class AI:
    def __init__(self) -> None:
        self._client = None
        self._checked = False
        self.provider = "unknown"
        self.base_url: str | None = None
        self.default_text_model = DEFAULT_OPENAI_TEXT_MODEL
        self.default_vision_model = DEFAULT_OPENAI_VISION_MODEL
        self._response_cache: dict[str, AIResult] = {}
        self._cache_lock = threading.Lock()

    def _resolve_config(self) -> tuple[str | None, str | None, str, str, str]:
        explicit_base = os.getenv("OPENAI_BASE_URL") or os.getenv("GADINTEL_BASE_URL")
        api_key = (
            os.getenv("OPENAI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )

        provider = os.getenv("GADINTEL_PROVIDER", "auto").strip().lower()

        if provider == "auto":
            if explicit_base and "generativelanguage" in explicit_base:
                provider = "gemini"
            elif os.getenv("GEMINI_API_KEY") and not os.getenv("OPENAI_API_KEY"):
                provider = "gemini"
            else:
                provider = "openai"

        if provider == "gemini":
            base_url = explicit_base or GEMINI_OPENAI_BASE_URL
            default_text = os.getenv("GADINTEL_TEXT_MODEL") or DEFAULT_GEMINI_TEXT_MODEL
            default_vision = os.getenv("GADINTEL_VISION_MODEL") or DEFAULT_GEMINI_VISION_MODEL
        else:
            base_url = explicit_base
            default_text = os.getenv("GADINTEL_TEXT_MODEL") or DEFAULT_OPENAI_TEXT_MODEL
            default_vision = os.getenv("GADINTEL_VISION_MODEL") or DEFAULT_OPENAI_VISION_MODEL

        return api_key, base_url, provider, default_text, default_vision

    def _get_client(self):
        if self._checked:
            return self._client

        self._checked = True

        api_key, base_url, provider, default_text, default_vision = self._resolve_config()

        self.provider = provider
        self.base_url = base_url
        self.default_text_model = default_text
        self.default_vision_model = default_vision

        USAGE.set_provider(provider, base_url)

        if OpenAI is None:
            if require_ai():
                raise RuntimeError("openai package is not installed but GADINTEL_REQUIRE_AI=1.")
            return None

        if not api_key:
            if require_ai():
                raise RuntimeError(
                    "No API key found. Set OPENAI_API_KEY, GEMINI_API_KEY, or GOOGLE_API_KEY. "
                    "GADINTEL_REQUIRE_AI=1 forbids silent fallback."
                )
            return None

        kwargs: dict[str, Any] = {"api_key": api_key, "max_retries": 0, "timeout": 60.0}
        if base_url:
            kwargs["base_url"] = base_url

        try:
            self._client = OpenAI(**kwargs)
        except Exception as exc:
            if require_ai():
                raise RuntimeError(f"Failed to initialize AI client: {exc}") from exc
            return None

        return self._client

    def available(self) -> bool:
        return self._get_client() is not None

    def remaining_attempts(self) -> int:
        return _API_BUDGET.remaining()

    def _cache_key(
        self,
        system: str,
        user: str,
        images: list[str],
        model: str,
        max_tokens: int,
        temperature: float,
        require_visual: bool,
        allow_text_fallback: bool,
    ) -> str:
        payload = [
            "recovery-v1", self.provider, self.base_url, system, user, model, max_tokens, temperature,
            require_visual, allow_text_fallback, images,
        ]
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _get_cached(self, key: str) -> AIResult | None:
        with self._cache_lock:
            return self._response_cache.get(key)

    def _store_cache(self, key: str, result: AIResult) -> None:
        if not result.ok or result.fallback:
            return

        cached = AIResult(
            data=deepcopy(result.data or {}),
            ok=True,
            model=result.model,
            modality=result.modality,
            visual_inspection=result.visual_inspection,
            fallback=result.fallback,
            error=None,
            provider=result.provider,
        )

        with self._cache_lock:
            self._response_cache[key] = cached
        _persist_state()

    def _supports_response_format_json(self) -> bool:
        # Gemini's OpenAI-compatible endpoint may not support response_format
        # consistently across models/versions. Start without it for Gemini.
        return self.provider != "gemini"

    def _create(
        self,
        client,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None,
    ):
        allowed, reason = _API_BUDGET.acquire()
        if not allowed:
            raise _ApiBudgetExhausted(reason or "API attempt budget exhausted")
        _persist_state()  # Record the attempt before the HTTP request.
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        return client.chat.completions.create(**kwargs)

    def _parse_response(self, resp: Any) -> dict[str, Any]:
        try:
            content = resp.choices[0].message.content
        except Exception:
            content = None

        if content is None:
            # Some compatible providers may return a structured message object.
            try:
                content = resp.choices[0].message.model_dump().get("content")
            except Exception:
                content = None

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or ""))
                else:
                    parts.append(str(item))
            content = "\n".join(parts)

        try:
            return _parse_json_object(str(content or ""))
        except ValueError as exc:
            raise _InvalidModelJSON(str(exc)) from exc

    def _text_call(
        self,
        client,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> AIResult:
        attempts: list[dict[str, Any] | None] = []
        if self._supports_response_format_json():
            attempts.append({"type": "json_object"})
        attempts.append(None)

        last_exc: Exception | None = None
        budget_exhausted = False

        retries_used = 0
        json_retry = False
        while attempts:
            response_format = attempts.pop(0)
            messages = [
                {"role": "system", "content": system + ("\nReturn one compact JSON object; use double quotes, no comments or trailing commas." if json_retry else "")},
                {"role": "user", "content": user},
            ]
            resp = None
            try:
                resp = self._create(
                    client=client,
                    model=model,
                    messages=messages,
                    max_tokens=max(max_tokens, 2400) if json_retry else max_tokens,
                    temperature=temperature,
                    response_format=response_format,
                )
                data = self._parse_response(resp)
                USAGE.record_call(
                    model=model,
                    usage=getattr(resp, "usage", None),
                    success=True,
                    modality="text",
                    provider=self.provider,
                )
                return AIResult(
                    data=data,
                    ok=True,
                    model=model,
                    modality="text",
                    visual_inspection=False,
                    fallback=False,
                    error=None,
                    provider=self.provider,
                )
            except _ApiBudgetExhausted as exc:
                last_exc = exc
                budget_exhausted = True
                break
            except Exception as exc:
                last_exc = exc
                USAGE.record_call(
                    model=model,
                    usage=getattr(resp, "usage", None),
                    success=False,
                    modality="text",
                    provider=self.provider,
                )
                if getattr(exc, "status_code", None) == 429:
                    _API_BUDGET.blocked = True
                    last_exc = RuntimeError("API attempt budget paused: provider returned HTTP 429")
                    break
                if isinstance(exc, _InvalidModelJSON) and not json_retry and _API_BUDGET.remaining() > 0:
                    json_retry = True
                    print("Invalid model JSON; retrying once with stricter JSON instructions.", flush=True)
                    attempts.insert(0, response_format)
                    continue
                # Retry only temporary transport/server errors; quota and
                # authentication failures must not trigger repeated requests.
                transient = (
                    getattr(exc, "status_code", None) in {408, 500, 502, 503, 504}
                    or isinstance(exc, (TimeoutError, ConnectionError))
                    or (APIConnectionError is not None and isinstance(exc, APIConnectionError))
                )
                if transient and retries_used < 2 and _API_BUDGET.remaining() > 0:
                    retries_used += 1
                    delay = 5 * (2 ** (retries_used - 1))
                    print(f"Temporary text API failure; retry {retries_used}/2 in {delay}s.", flush=True)
                    time.sleep(delay)
                    attempts.insert(0, response_format)
                elif transient or getattr(exc, "status_code", None) in {401, 403, 429}:
                    break

        error = str(last_exc) if last_exc else "Unknown text model failure"
        if budget_exhausted:
            error = "API attempt budget exhausted"

        return AIResult(
            data=None,
            ok=False,
            model=model,
            modality="text",
            visual_inspection=False,
            fallback=False,
            error=error,
            provider=self.provider,
        )

    def _vision_call(
        self,
        client,
        system: str,
        user: str,
        images: list[str],
        model: str,
        max_tokens: int,
        temperature: float,
        require_visual: bool,
        allow_text_fallback: bool,
    ) -> AIResult:
        attempts: list[dict[str, Any] | None] = []
        if self._supports_response_format_json():
            attempts.append({"type": "json_object"})
        attempts.append(None)

        last_exc: Exception | None = None
        budget_exhausted = False

        retries_used = 0
        json_retry = False
        while attempts:
            response_format = attempts.pop(0)
            content: list[dict[str, Any]] = [{"type": "text", "text": user}]
            for img in images:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": img,
                            "detail": "high" if system.startswith("GAdIntel V3 targeted placement approval v1.") else "low",
                        },
                    }
                )

            messages = [
                {"role": "system", "content": system + ("\nReturn one compact JSON object using double quotes, no comments or trailing commas." if json_retry else "")},
                {"role": "user", "content": content},
            ]

            resp = None
            try:
                resp = self._create(
                    client=client,
                    model=model,
                    messages=messages,
                    max_tokens=max(max_tokens, 2400) if json_retry else max_tokens,
                    temperature=temperature,
                    response_format=response_format,
                )
                data = self._parse_response(resp)
                USAGE.record_call(
                    model=model,
                    usage=getattr(resp, "usage", None),
                    success=True,
                    modality="vision",
                    provider=self.provider,
                )
                return AIResult(
                    data=data,
                    ok=True,
                    model=model,
                    modality="vision",
                    visual_inspection=True,
                    fallback=False,
                    error=None,
                    provider=self.provider,
                )
            except _ApiBudgetExhausted as exc:
                last_exc = exc
                budget_exhausted = True
                break
            except Exception as exc:
                last_exc = exc
                USAGE.record_call(
                    model=model,
                    usage=getattr(resp, "usage", None),
                    success=False,
                    modality="vision",
                    provider=self.provider,
                )
                if getattr(exc, "status_code", None) == 429:
                    _API_BUDGET.blocked = True
                    budget_exhausted = True
                    break
                if isinstance(exc, _InvalidModelJSON) and not json_retry and _API_BUDGET.remaining() > 0:
                    json_retry = True
                    print("Invalid vision JSON; retrying once.", flush=True)
                    attempts.insert(0, response_format)
                    continue
                transient = (
                    getattr(exc, "status_code", None) in {408, 500, 502, 503, 504}
                    or isinstance(exc, (TimeoutError, ConnectionError))
                    or (APIConnectionError is not None and isinstance(exc, APIConnectionError))
                )
                if transient and retries_used < 2 and _API_BUDGET.remaining() > 0:
                    retries_used += 1
                    delay = 5 * (2 ** (retries_used - 1))
                    print(f"Temporary vision API failure; retry {retries_used}/2 in {delay}s.", flush=True)
                    time.sleep(delay)
                    attempts.insert(0, response_format)
                elif transient or getattr(exc, "status_code", None) in {401, 403}:
                    break

        vision_error = str(last_exc) if last_exc else "Unknown vision model failure"
        if budget_exhausted:
            vision_error = "API attempt budget exhausted"

        if budget_exhausted:
            return AIResult(
                data=None,
                ok=False,
                model=model,
                modality="vision",
                visual_inspection=False,
                fallback=False,
                error=vision_error,
                provider=self.provider,
            )

        if require_visual:
            return AIResult(
                data=None,
                ok=False,
                model=model,
                modality="vision",
                visual_inspection=False,
                fallback=False,
                error=vision_error,
                provider=self.provider,
            )

        if allow_text_fallback:
            if _API_BUDGET.remaining() <= 0:
                return AIResult(
                    data=None,
                    ok=False,
                    model=model,
                    modality="vision",
                    visual_inspection=False,
                    fallback=False,
                    error=f"Vision failed, text fallback skipped because budget exhausted: {vision_error}",
                    provider=self.provider,
                )

            text_model = os.getenv("GADINTEL_TEXT_MODEL") or self.default_text_model
            text_result = self._text_call(
                client=client,
                system=system
                + "\n\nNo images are available. Answer from supplied metadata only and do not claim visual inspection.",
                user=user,
                model=text_model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            text_result.fallback = True
            text_result.visual_inspection = False
            text_result.error = f"Vision failed, text fallback used: {vision_error}"
            return text_result

        return AIResult(
            data=None,
            ok=False,
            model=model,
            modality="vision",
            visual_inspection=False,
            fallback=False,
            error=vision_error,
            provider=self.provider,
        )

    def chat_json_result(
        self,
        system: str,
        user: str,
        images: list[str] | None = None,
        model: str | None = None,
        max_tokens: int = 1200,
        temperature: float = 0.0,
        require_visual: bool = False,
        allow_text_fallback: bool = True,
    ) -> AIResult:
        client = self._get_client()
        images = images or []

        use_model = model or (self.default_vision_model if images or require_visual else self.default_text_model)

        if require_visual and not images:
            return AIResult(
                data=None,
                ok=False,
                model=use_model,
                modality="none",
                visual_inspection=False,
                error="Required visual inspection has no images or video frames.",
                provider=self.provider,
            )

        cache_key = self._cache_key(
            system=system,
            user=user,
            images=images,
            model=use_model,
            max_tokens=max_tokens,
            temperature=temperature,
            require_visual=require_visual,
            allow_text_fallback=allow_text_fallback,
        )

        cached = self._get_cached(cache_key)
        if cached is not None:
            USAGE.record_cache_hit()
            return AIResult(
                data=deepcopy(cached.data or {}),
                ok=True,
                model=cached.model,
                modality=cached.modality,
                visual_inspection=cached.visual_inspection,
                fallback=cached.fallback,
                error=None,
                provider=cached.provider,
            )

        if client is None:
            return AIResult(
                data=None,
                ok=False,
                model=use_model,
                modality="none",
                visual_inspection=False,
                fallback=False,
                error="AI client unavailable",
                provider=self.provider,
            )

        if images:
            result = self._vision_call(
                client=client,
                system=system,
                user=user,
                images=images,
                model=use_model,
                max_tokens=max_tokens,
                temperature=temperature,
                require_visual=require_visual,
                allow_text_fallback=allow_text_fallback,
            )
        else:
            result = self._text_call(
                client=client,
                system=system,
                user=user,
                model=use_model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        if result.ok:
            self._store_cache(cache_key, result)

        return result

    def chat_json(
        self,
        system: str,
        user: str,
        images: list[str] | None = None,
        model: str | None = None,
        max_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> dict[str, Any] | None:
        """
        Backward-compatible wrapper.

        New Phase 3B code should use chat_json_result() so it can distinguish
        vision success, text fallback, and failure.
        """
        result = self.chat_json_result(
            system=system,
            user=user,
            images=images,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            require_visual=False,
            allow_text_fallback=True,
        )
        return result.data if result.ok else None


AI_CLIENT = AI()


def _persist_state() -> None:
    if _STATE_PATH is None:
        return
    _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "version": 1,
        "attempts_used": _API_BUDGET.used,
        "attempt_limit": _API_BUDGET.max_attempts,
        "last_attempt_wall_time": time.time() if _API_BUDGET.used else 0,
        "usage": asdict(USAGE),
        "responses": {key: asdict(value) for key, value in AI_CLIENT._response_cache.items()},
    }
    temp = _STATE_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    temp.replace(_STATE_PATH)


def _restore_state() -> None:
    if _STATE_PATH is None or not _STATE_PATH.exists():
        return
    state = json.loads(_STATE_PATH.read_text(encoding="utf-8"))
    if state.get("version") != 1:
        raise RuntimeError("Incompatible recovery state version")
    if int(state["attempt_limit"]) != _API_BUDGET.max_attempts:
        raise RuntimeError("Recovery state API limit differs; keep the same limit on resume")
    _API_BUDGET.used = int(state["attempts_used"])
    if not 0 <= _API_BUDGET.used <= _API_BUDGET.max_attempts:
        raise RuntimeError("Invalid saved attempt count")
    usage = state["usage"]
    USAGE.by_model = {k: ModelUsage(**v) for k, v in usage["by_model"].items()}
    USAGE.provider = usage["provider"]
    USAGE.base_url = usage["base_url"]
    USAGE.started_at = usage["started_at"]
    USAGE.cache_hits = int(usage["cache_hits"])
    AI_CLIENT._response_cache = {k: AIResult(**v) for k, v in state["responses"].items()}
    # Conservative cooldown after an interrupted process: no new request until
    # the old 60-second window is definitely over.
    elapsed = max(0.0, time.time() - float(state.get("last_attempt_wall_time", 0)))
    if _API_BUDGET.used and elapsed < 60:
        _API_BUDGET.window.extend([time.monotonic() - elapsed] * _API_BUDGET.rpm)
    print(f"Recovered {len(AI_CLIENT._response_cache)} cached responses; {_API_BUDGET.used} attempts already used.", flush=True)


_restore_state()


def _parse_json_object(text: str) -> dict[str, Any]:
    text = str(text or "").strip()
    if not text:
        raise ValueError("Model returned an empty response")

    # Strip common markdown fences.
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)

    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("Model response is not a JSON object") from exc
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Model response is not a JSON object")
    return value


def write_usage_report(
    request_count: int,
    output_path: Path = USAGE_REPORT,
    force: bool = True,
) -> None:
    """
    Write the genuine usage report from the agent run.

    The evaluator must not call this function. Evaluation should only validate
    the report produced by code/main.py.
    """
    if _env_flag("GADINTEL_DISABLE_USAGE_WRITE", "0"):
        return

    if output_path.exists() and not force:
        if _env_flag("GADINTEL_PRESERVE_EXISTING_USAGE", "0"):
            return

    USAGE.write_markdown(output_path, request_count=request_count)
    print(f"Wrote usage report to {output_path}")
