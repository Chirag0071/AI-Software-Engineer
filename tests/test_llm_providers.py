import json
import time
from types import SimpleNamespace

import httpx
import pytest
from openai import RateLimitError

from backend import llm


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (
        "LLM_PROVIDER", "MODEL", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY", "LLM_API_KEY", "LLM_BASE_URL", "MODEL_CODER",
        "MODEL_DEBUGGER", "LLM_MAX_CONTEXT_CHARS", "LLM_MAX_FILE_CHARS",
        "LLM_MAX_OUTPUT_TOKENS", "LLM_MAX_OUTPUT_TOKENS_INTELLIGENCE",
        "NVIDIA_API_KEY", "LLM_FALLBACKS", "LLM_HEDGE_SECONDS",
        "GEMINI_MODEL", "GROQ_MODEL", "NVIDIA_MODEL", "OPENROUTER_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


def test_default_primary_is_gemini_for_every_agent():
    assert llm.get_provider() == "gemini"
    assert llm.get_model() == "gemini-3.8-flash"
    assert llm.get_model("coder") == "gemini-3.8-flash"
    assert llm.get_model("intelligence") == "gemini-3.8-flash"


def test_unknown_provider_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError, match="Unsupported"):
        llm.get_provider()


def test_missing_primary_key_message():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        llm.get_api_key()


def test_unsupported_provider_lists_choices(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    with pytest.raises(ValueError, match="Choose one of: gemini, groq, nvidia, openrouter"):
        llm.get_provider()


def test_provider_request_settings_are_configurable(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    assert llm.get_context_char_limit() == 120_000
    monkeypatch.setenv("LLM_MAX_CONTEXT_CHARS", "70000")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS_INTELLIGENCE", "16000")
    assert llm.get_context_char_limit() == 70_000
    assert llm.get_output_token_limit(12_000, agent="intelligence") == 16_000


def test_openrouter_api_key_alias(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-key")
    assert llm.get_api_key() == "router-key"


def test_single_model_is_used_even_if_agent_override_is_set(monkeypatch):
    monkeypatch.setenv("MODEL", "base-model")
    monkeypatch.setenv("MODEL_CODER", "strong-model")
    assert llm.get_model("coder") == "base-model"
    assert llm.get_model("debugger") == "base-model"
    assert llm.get_model() == "base-model"


def test_clean_json_text_strips_fences_and_chatter():
    assert json.loads(llm.clean_json_text('```json\n{"a": 1}\n```')) == {"a": 1}
    assert json.loads(llm.clean_json_text('Sure! Here it is: {"a": 2} thanks')) == {"a": 2}
    assert llm.clean_json_text('{"a": 3}') == '{"a": 3}'


def test_client_factory_uses_gemini_and_skips_fallbacks_without_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    client = llm.get_llm_client()
    assert isinstance(client, llm._CompatClient)
    comp = client.chat.completions
    assert "generativelanguage.googleapis.com" in str(comp._client.base_url)
    assert comp._fallbacks == []


def test_fallbacks_follow_order_and_need_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("GROQ_API_KEY", "q")
    monkeypatch.setenv("NVIDIA_API_KEY", "n")
    comp = llm.get_llm_client().chat.completions
    assert [f[0] for f in comp._fallbacks] == ["groq", "nvidia"]
    assert comp._fallbacks[0][1] == llm._DEFAULT_MODELS["groq"]
    monkeypatch.setenv("GROQ_MODEL", "my-qwen")
    monkeypatch.setenv("LLM_FALLBACKS", "nvidia,groq,gemini")
    comp = llm.get_llm_client().chat.completions
    assert [(f[0], f[1]) for f in comp._fallbacks] == [
        ("nvidia", llm._DEFAULT_MODELS["nvidia"]), ("groq", "my-qwen"),
    ]


def _response(text):
    msg = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeOpenAI:
    def __init__(self, reply='```json\n{"ok": true}\n```'):
        self.calls, self.reply = [], reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return _response(self.reply)


KW = dict(
    model="m",
    messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}],
    reasoning_effort="low",
    response_format={"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}}},
)


def test_schema_is_sent_as_prompt_instruction_and_output_cleaned():
    fake = FakeOpenAI()
    resp = llm._Completions(fake, "gemini").create(**KW)
    assert len(fake.calls) == 1
    assert "reasoning_effort" not in fake.calls[0]
    assert "response_format" not in fake.calls[0]
    assert "JSON matching this schema" in fake.calls[0]["messages"][0]["content"]
    assert json.loads(resp.choices[0].message.content) == {"ok": True}


def test_non_format_errors_are_not_swallowed():
    req = httpx.Request("POST", "http://test")
    err = RateLimitError("429 rate limit", response=httpx.Response(429, request=req), body=None)

    class Boom:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(err)))

    with pytest.raises(RateLimitError):
        llm._Completions(Boom(), "gemini").create(**KW)


# ---------------------------------------------------------------- fallback
class Stub:
    """Fake provider client: sleeps ``delay`` then replies or raises."""

    def __init__(self, text="ok", delay=0.0, error=None):
        self.text, self.delay, self.error = text, delay, error
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        time.sleep(self.delay)
        if self.error:
            raise self.error
        return _response(self.text)


def _race(primary, *fallbacks, hedge=0.2):
    comp = llm._Completions(
        primary, "gemini",
        [(f"p{i}", f"model{i}", c) for i, c in enumerate(fallbacks)],
        hedge_delay=hedge,
    )
    return comp.create(model="main-model", messages=[{"role": "user", "content": "u"}])


def test_primary_answer_never_touches_fallback():
    primary, backup = Stub("primary"), Stub("backup")
    assert _race(primary, backup).choices[0].message.content == "primary"
    assert primary.calls[0]["model"] == "main-model"
    assert backup.calls == []


def test_error_fails_over_immediately_with_fallback_model_id():
    primary = Stub(error=RuntimeError("503"))
    backup = Stub("backup")
    start = time.time()
    assert _race(primary, backup, hedge=5).choices[0].message.content == "backup"
    assert time.time() - start < 2
    assert backup.calls[0]["model"] == "model0"


def test_slow_primary_is_hedged_and_faster_backup_wins():
    primary, backup = Stub("slow", delay=1.5), Stub("fast")
    start = time.time()
    assert _race(primary, backup, hedge=0.2).choices[0].message.content == "fast"
    assert time.time() - start < 1.2


def test_empty_answer_counts_as_failure():
    assert _race(Stub(""), Stub("real")).choices[0].message.content == "real"


def test_chain_of_three_reaches_last_model():
    result = _race(Stub(error=ValueError("a")), Stub(error=ValueError("b")), Stub("third"))
    assert result.choices[0].message.content == "third"


def test_all_failing_raises_combined_error():
    with pytest.raises(llm.LLMUnavailableError, match="p0/model0"):
        _race(Stub(error=ValueError("a")), Stub(error=ValueError("b")))


def test_fallback_output_is_json_cleaned():
    backup = Stub('```json\n{"ok": true}\n```')
    comp = llm._Completions(
        Stub(error=RuntimeError("x")), "gemini", [("groq", "m", backup)], hedge_delay=1
    )
    resp = comp.create(**KW)
    assert json.loads(resp.choices[0].message.content) == {"ok": True}
    assert "JSON matching this schema" in backup.calls[0]["messages"][0]["content"]