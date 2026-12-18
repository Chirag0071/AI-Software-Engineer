"""LLM provider layer with automatic fallback.

``LLM_PROVIDER`` is the PRIMARY provider (default ``gemini``). Every request goes
to it first. If it errors, returns an empty answer, or has not answered within
``LLM_HEDGE_SECONDS``, the next provider in ``LLM_FALLBACKS`` is started in
parallel and the first usable answer wins. Providers without an API key are
skipped, so Gemini-only setups keep working unchanged.

    LLM_PROVIDER  = gemini | groq | nvidia | openrouter     (primary)
    LLM_FALLBACKS = groq,nvidia                             (in order)
    MODEL         = model id for the primary provider (optional)
    GEMINI_MODEL / GROQ_MODEL / NVIDIA_MODEL / OPENROUTER_MODEL
                  = model id used when that provider is a fallback

Keys: GEMINI_API_KEY (or GOOGLE_API_KEY), GROQ_API_KEY, NVIDIA_API_KEY,
OPENROUTER_API_KEY. All providers speak the OpenAI-compatible chat API.

API keys are only ever read from the environment - never hard-code them.
"""
from __future__ import annotations

import copy
import json
import logging
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from dotenv import load_dotenv

load_dotenv()

SUPPORTED_PROVIDERS = ("gemini", "groq", "nvidia", "openrouter")

logger = logging.getLogger(__name__)

# Model ids are the most likely thing to go stale: verify them with
# ``python -m backend.llm`` and override with *_MODEL variables in .env.
_DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "groq": "qwen/qwen3.8-27b",
    "nvidia": "z-ai/glm-5.3-flash",
    "openrouter": "nvidia/nemotron-3-ultra-550b-a55b:free",
}
_BASE_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
_KEY_VARS = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "nvidia": ("NVIDIA_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
}
_DEFAULT_FALLBACKS = "groq,nvidia"


def get_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider: {provider}. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}"
        )
    return provider


def _key_for(provider: str) -> str:
    for var in _KEY_VARS[provider]:
        value = (os.getenv(var) or "").strip()
        if value:
            return value
    return ""


def get_api_key() -> str:
    provider = get_provider()
    value = _key_for(provider)
    if value:
        return value
    raise ValueError(
        f"{_KEY_VARS[provider][0]} is missing (needed for LLM_PROVIDER={provider})."
    )


def get_fallback_providers() -> list[str]:
    """Fallback providers in priority order: valid, distinct, and with a key set."""
    primary = get_provider()
    raw = os.getenv("LLM_FALLBACKS")
    if raw is None:
        raw = _DEFAULT_FALLBACKS
    result: list[str] = []
    for name in raw.split(","):
        name = name.strip().lower()
        if not name or name == primary or name in result:
            continue
        if name not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider in LLM_FALLBACKS: {name}. "
                f"Choose from: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        if _key_for(name):
            result.append(name)
    return result


def get_fallback_model(provider: str) -> str:
    return (
        os.getenv(f"{provider.upper()}_MODEL", "").strip()
        or _DEFAULT_MODELS[provider]
    )


def get_model(agent: str | None = None) -> str:
    """Return one model id shared by every agent in the application."""
    provider = get_provider()
    model = os.getenv("MODEL", "").strip() or _DEFAULT_MODELS[provider]
    return model


def _int_setting(name: str, default: int, minimum: int = 1) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return parsed


def get_context_char_limit() -> int:
    """Repository context budget, configurable without changing code."""
    return _int_setting("LLM_MAX_CONTEXT_CHARS", 120_000)


def get_file_char_limit() -> int:
    return _int_setting("LLM_MAX_FILE_CHARS", 20_000)


def get_output_token_limit(default: int = 8_000, agent: str | None = None) -> int:
    if agent:
        specific = os.getenv(f"LLM_MAX_OUTPUT_TOKENS_{agent.upper()}", "").strip()
        if specific:
            return _int_setting(f"LLM_MAX_OUTPUT_TOKENS_{agent.upper()}", default)
    return _int_setting("LLM_MAX_OUTPUT_TOKENS", default)


def _client_timeout() -> int:
    return _int_setting("LLM_TIMEOUT_SECONDS", 120)


def _client_retries() -> int:
    return _int_setting("LLM_CLIENT_RETRIES", 2, minimum=0)


def get_hedge_seconds() -> float:
    """Seconds to wait for a model before also asking the next one."""
    return float(_int_setting("LLM_HEDGE_SECONDS", 30))


# ----------------------------------------------------------------------------
# OpenAI-compatible adapter
# ----------------------------------------------------------------------------
def clean_json_text(text: str) -> str:
    """Strip markdown fences / chatter so json.loads() can parse the reply."""
    text = (text or "").strip()
    # Reasoning models may prefix <think>...</think>; braces inside it would
    # otherwise confuse the JSON extraction below.
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    text = text.strip()
    if text and text[0] not in "{[":
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text


class LLMUnavailableError(RuntimeError):
    """Every configured provider failed or returned an empty answer."""


def _usable(response) -> bool:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return False
    message = getattr(choices[0], "message", None)
    return bool(message is not None and (message.content or "").strip())


class _Completions:
    """OpenAI-compatible calls with prompt-based JSON instructions.

    Not every hosted model supports response_format, so the JSON schema is put
    in the system prompt instead of being sent as an API parameter.

    ``fallbacks`` is an optional list of ``(provider, model, client)``. When
    given, the next entry is started if the current one fails, answers empty,
    or is slower than ``hedge_delay`` seconds. First usable answer wins.
    """

    def __init__(self, client, provider: str, fallbacks=None, hedge_delay=None):
        self._client = client
        self._provider = provider
        self._fallbacks = list(fallbacks or [])
        self._hedge_delay = hedge_delay

    def create(self, **kwargs):
        kwargs.pop("reasoning_effort", None)
        wanted = kwargs.get("response_format")
        if wanted and wanted.get("type") == "json_schema":
            kwargs = self._with_json_schema_instruction(kwargs)
        else:
            kwargs.pop("response_format", None)
        if not self._fallbacks:
            response = self._client.chat.completions.create(**kwargs)
        else:
            response = self._race(kwargs)
        self._clean(response)
        return response

    def _race(self, kwargs: dict):
        primary_model = kwargs.get("model")
        attempts = [(self._provider, primary_model, self._client)] + self._fallbacks
        hedge = self._hedge_delay if self._hedge_delay is not None else get_hedge_seconds()
        executor = ThreadPoolExecutor(max_workers=len(attempts))
        running: dict = {}
        errors: list[tuple[str, Exception]] = []
        started = 0

        def launch() -> None:
            nonlocal started
            provider, model, client = attempts[started]
            started += 1
            call = copy.deepcopy(kwargs)
            call["model"] = model
            future = executor.submit(client.chat.completions.create, **call)
            running[future] = f"{provider}/{model}"

        try:
            launch()
            while running:
                done, _ = wait(running, timeout=hedge, return_when=FIRST_COMPLETED)
                for future in done:
                    label = running.pop(future)
                    try:
                        response = future.result()
                    except Exception as exc:  # noqa: BLE001 - try the next model
                        logger.warning("LLM %s failed: %s", label, exc)
                        errors.append((label, exc))
                        continue
                    if _usable(response):
                        if label != f"{attempts[0][0]}/{attempts[0][1]}":
                            logger.info("LLM answered by fallback %s", label)
                        return response
                    logger.warning("LLM %s returned an empty answer", label)
                    errors.append((label, ValueError("empty response")))
                if started < len(attempts):
                    launch()  # slow or failed -> bring in the next model
            summary = " | ".join(f"{name}: {exc}" for name, exc in errors)
            raise LLMUnavailableError(f"All LLM providers failed. {summary}") from (
                errors[0][1] if errors else None
            )
        finally:
            # Threads cannot be killed; losers finish in the background and are
            # ignored. Their client timeout bounds how long they linger.
            executor.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _with_json_schema_instruction(kwargs: dict) -> dict:
        shaped = copy.deepcopy(kwargs)
        schema = (shaped.pop("response_format").get("json_schema") or {}).get("schema", {})
        instruction = (
            "\n\nReply with ONLY valid JSON matching this schema. Do not include "
            "markdown, explanations, or reasoning outside the JSON object.\n"
            + json.dumps(schema, separators=(",", ":"))
        )
        messages = shaped.get("messages", [])
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = f"{messages[0]['content']}{instruction}"
        else:
            messages.insert(0, {"role": "system", "content": instruction.strip()})
        return shaped

    @staticmethod
    def _clean(response) -> None:
        for choice in getattr(response, "choices", []) or []:
            message = getattr(choice, "message", None)
            if message is None:
                continue
            if not message.content:
                # Some reasoning models put the answer in a reasoning field.
                fallback = (
                    getattr(message, "reasoning", None)
                    or getattr(message, "reasoning_content", None)
                )
                if isinstance(fallback, str) and "{" in fallback:
                    message.content = fallback
            if message.content:
                message.content = clean_json_text(message.content)


class _Chat:
    def __init__(self, client, provider: str, fallbacks=None):
        self.completions = _Completions(client, provider, fallbacks)


class _CompatClient:
    def __init__(self, client, provider: str, fallbacks=None):
        self.chat = _Chat(client, provider, fallbacks)


def _build_client(provider: str, retries: int):
    from openai import OpenAI

    return OpenAI(
        api_key=_key_for(provider),
        base_url=_BASE_URLS[provider],
        max_retries=retries,
        timeout=_client_timeout(),
    )


def get_llm_client():
    """Return the configured chat client (primary provider + fallbacks)."""
    from openai import OpenAI

    provider = get_provider()
    fallback_names = get_fallback_providers()
    # With fallbacks, fail over quickly instead of retrying a rate-limited model.
    retries = min(_client_retries(), 1) if fallback_names else _client_retries()
    client = OpenAI(
        api_key=get_api_key(),
        base_url=os.getenv("LLM_BASE_URL", "").strip() or _BASE_URLS[provider],
        max_retries=retries,
        timeout=_client_timeout(),
    )
    fallbacks = [
        (name, get_fallback_model(name), _build_client(name, retries))
        for name in fallback_names
    ]
    return _CompatClient(client, provider, fallbacks)


def list_models() -> None:
    """Print the real model ids of every provider that has a key set."""
    for name in SUPPORTED_PROVIDERS:
        if not _key_for(name):
            print(f"--- {name}: no key set\n")
            continue
        try:
            ids = sorted(m.id for m in _build_client(name, 0).models.list().data)
        except Exception as exc:  # noqa: BLE001
            print(f"--- {name}: error: {exc}\n")
            continue
        print(f"--- {name} ---")
        print("\n".join(ids), "\n")


if __name__ == "__main__":
    list_models()