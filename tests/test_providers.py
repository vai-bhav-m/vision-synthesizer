"""Provider adapters: request/response translation with fake clients (no network, no keys)."""

from __future__ import annotations

import base64
import inspect
import json

import pytest

anthropic = pytest.importorskip("anthropic")
openai = pytest.importorskip("openai")
httpx2 = pytest.importorskip("httpx2")

from synthesizer.agent.providers import (  # noqa: E402
    AnthropicProvider,
    OpenAIProvider,
    make_provider,
)
from synthesizer.agent.types import (  # noqa: E402
    ImagePart,
    Message,
    ProviderError,
    TextPart,
    ToolCall,
    ToolResult,
    ToolSpec,
)

PNG = b"\x89PNG\r\n\x1a\nfake"
PNG_B64 = base64.standard_b64encode(PNG).decode()
TOOLS = [
    ToolSpec("render_preview", "Render a labelled preview.", {"type": "object", "properties": {"n": {"type": "integer"}}}),
    ToolSpec("validate", "Validate the spec.", {"type": "object", "properties": {}}),
]


# --------------------------------------------------------------------------- fakes


class _Recorder:
    def __init__(self, response=None, exc=None):
        self.calls: list[dict] = []
        self.response = response
        self.exc = exc

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return self.response


class FakeAnthropic:
    def __init__(self, response=None, exc=None):
        self.messages = _Recorder(response, exc)

        class _Beta:
            pass

        self.beta = _Beta()
        self.beta.messages = _Recorder(response, exc)


class FakeOpenAI:
    def __init__(self, response=None, exc=None):
        class _Chat:
            pass

        self.chat = _Chat()
        self.chat.completions = _Recorder(response, exc)


def claude_msg(content, stop_reason="end_turn", stop_details=None, model="claude-opus-5-5", usage=None):
    return anthropic.types.beta.BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": stop_details,
            "usage": usage
            or {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_creation_input_tokens": 50,
                "cache_read_input_tokens": 900,
            },
        }
    )


def oai_completion(message, finish_reason="stop", usage=None):
    return openai.types.chat.ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
            "usage": usage
            or {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        }
    )


def _status_error(cls, status, sdk_httpx=httpx2, url="https://api.example.com/v1/x"):
    req = sdk_httpx.Request("POST", url)
    resp = sdk_httpx.Response(status, request=req, json={"error": {"message": "boom"}})
    return cls("boom", response=resp, body=None)


def conversation():
    """user -> assistant(thinking + 2 tool calls, raw from Claude) -> tool results (one with image)."""
    raw = [
        {"type": "thinking", "thinking": "", "signature": "sig-abc"},
        {"type": "text", "text": "Let me look."},
        {"type": "tool_use", "id": "toolu_1", "name": "render_preview", "input": {"n": 2}},
        {"type": "tool_use", "id": "toolu_2", "name": "validate", "input": {}},
    ]
    return [
        Message("user", parts=[TextPart("Make a dataset"), ImagePart(PNG)]),
        Message(
            "assistant",
            parts=[TextPart("Let me look.")],
            tool_calls=[ToolCall("toolu_1", "render_preview", {"n": 2}), ToolCall("toolu_2", "validate", {})],
            raw=raw,
            provider="anthropic",
        ),
        Message(
            "tool",
            results=[
                ToolResult("toolu_1", [TextPart("rendered 2 frames"), ImagePart(PNG)]),
                ToolResult("toolu_2", [TextPart("schema error: x")], is_error=True),
            ],
        ),
    ]


# --------------------------------------------------------------------------- Anthropic: requests


def test_anthropic_request_translation():
    fake = FakeAnthropic(claude_msg([{"type": "text", "text": "done"}]))
    p = AnthropicProvider(client=fake)
    msgs = conversation()
    snapshot = repr(msgs)
    p.complete("SYSTEM", msgs, TOOLS)
    assert repr(msgs) == snapshot  # not mutated

    assert fake.messages.calls == []  # fallbacks on by default -> beta endpoint
    kw = fake.beta.messages.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["max_tokens"] == 16000
    assert kw["system"] == "SYSTEM"
    assert kw["cache_control"] == {"type": "ephemeral"}
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert kw["tool_choice"] == {"type": "auto"}
    assert "thinking" not in kw and "output_config" not in kw
    assert [t["name"] for t in kw["tools"]] == ["render_preview", "validate"]
    assert kw["tools"][0]["input_schema"] == TOOLS[0].input_schema

    user, assistant, results = kw["messages"]
    assert user["role"] == "user"
    assert user["content"][1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64},
    }
    # raw replay, thinking block included and unchanged
    assert assistant == {"role": "assistant", "content": conversation()[1].raw}
    # all tool results in ONE user message, image inside the tool_result
    assert results["role"] == "user"
    tr1, tr2 = results["content"]
    assert tr1["type"] == "tool_result" and tr1["tool_use_id"] == "toolu_1"
    assert tr1["content"][0] == {"type": "text", "text": "rendered 2 frames"}
    assert tr1["content"][1]["type"] == "image" and tr1["content"][1]["source"]["data"] == PNG_B64
    assert "is_error" not in tr1
    assert tr2["is_error"] is True


def test_anthropic_effort_and_no_fallbacks():
    fake = FakeAnthropic(claude_msg([{"type": "text", "text": "ok"}]))
    p = AnthropicProvider(client=fake, effort="high", fallbacks=False)
    p.complete("", [Message("user", parts=[TextPart("hi")])], [])
    assert fake.beta.messages.calls == []
    kw = fake.messages.calls[0]
    assert kw["output_config"] == {"effort": "high"}
    assert "system" not in kw and "tools" not in kw and "tool_choice" not in kw
    assert "fallbacks" not in kw and "betas" not in kw


def test_anthropic_fallbacks_off_by_default_for_unsupported_model():
    fake = FakeAnthropic(claude_msg([{"type": "text", "text": "ok"}]))
    AnthropicProvider(model="claude-haiku-5-5", client=fake).complete("", [Message("user", parts=[TextPart("x")])], [])
    assert fake.messages.calls and not fake.beta.messages.calls


def test_anthropic_foreign_raw_is_rebuilt():
    fake = FakeAnthropic(claude_msg([{"type": "text", "text": "ok"}]))
    msgs = [
        Message("user", parts=[TextPart("hi")]),
        Message(
            "assistant",
            parts=[TextPart("calling")],
            tool_calls=[ToolCall("call_9", "validate", {"a": 1})],
            raw={"role": "assistant", "content": "calling"},
            provider="openai",
        ),
        Message("tool", results=[ToolResult("call_9", [TextPart("ok")])]),
        Message("user", parts=[TextPart("and now?")]),
    ]
    AnthropicProvider(client=fake).complete("s", msgs, TOOLS)
    m = fake.beta.messages.calls[0]["messages"]
    assert m[1]["content"] == [
        {"type": "text", "text": "calling"},
        {"type": "tool_use", "id": "call_9", "name": "validate", "input": {"a": 1}},
    ]
    # tool result + following user text merged into a single user turn, results first
    assert len(m) == 3
    assert m[2]["content"][0]["type"] == "tool_result"
    assert m[2]["content"][1] == {"type": "text", "text": "and now?"}


def test_anthropic_kwargs_match_sdk_signature():
    real = anthropic.Anthropic(api_key="test")
    fake = FakeAnthropic(claude_msg([{"type": "text", "text": "ok"}]))
    AnthropicProvider(client=fake, effort="medium", thinking={"type": "adaptive"}).complete("s", conversation(), TOOLS)
    sent = set(fake.beta.messages.calls[0])
    params = set(inspect.signature(real.beta.messages.create).parameters)
    assert sent <= params, sent - params
    sent_plain = sent - {"betas", "fallbacks"}
    assert sent_plain <= set(inspect.signature(real.messages.create).parameters)


def test_anthropic_wire_body_through_real_sdk():
    """Serialise through the real SDK with a mock HTTP transport and check the JSON body."""
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta")
        return httpx2.Response(
            200,
            json={
                "id": "msg_2",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "s2"},
                    {"type": "tool_use", "id": "toolu_3", "name": "validate", "input": {}},
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 2},
            },
        )

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    p = AnthropicProvider(client=client, effort="low")
    reply = p.complete("SYS", conversation(), TOOLS)
    body = seen["body"]
    assert seen["beta"] == "server-side-fallback-2026-07-01"
    assert body["fallbacks"] == "default"
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["output_config"] == {"effort": "low"}
    assert body["messages"][1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-abc"}
    assert body["messages"][2]["content"][0]["content"][1]["source"]["data"] == PNG_B64
    assert reply.stop_reason == "tool_use"
    # the new turn's raw replays the thinking block on the next request
    assert reply.message.raw[0] == {"type": "thinking", "thinking": "", "signature": "s2"}
    p.complete("SYS", conversation() + [reply.message], TOOLS)
    assert seen["body"]["messages"][-1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "s2"}


# --------------------------------------------------------------------------- Anthropic: responses


def test_anthropic_response_text_and_usage():
    fake = FakeAnthropic(claude_msg([{"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": "All done."}]))
    r = AnthropicProvider(client=fake).complete("", [Message("user", parts=[TextPart("hi")])], [])
    assert r.stop_reason == "end_turn"
    assert [p.text for p in r.message.parts] == ["All done."]
    assert r.message.provider == "anthropic"
    assert r.message.raw[0]["type"] == "thinking"
    assert r.usage == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_creation_input_tokens": 50,
        "cache_read_input_tokens": 900,
    }
    json.dumps(r.message.raw)  # raw is JSON-serialisable (session persistence)


def test_anthropic_response_multiple_tool_use():
    content = [
        {"type": "text", "text": "Two calls."},
        {"type": "tool_use", "id": "t1", "name": "render_preview", "input": {"n": 1}},
        {"type": "tool_use", "id": "t2", "name": "validate", "input": {}},
    ]
    r = AnthropicProvider(client=FakeAnthropic(claude_msg(content, "tool_use"))).complete("", [Message("user", parts=[TextPart("x")])], TOOLS)
    assert r.stop_reason == "tool_use"
    assert [(c.id, c.name, c.arguments) for c in r.message.tool_calls] == [
        ("t1", "render_preview", {"n": 1}),
        ("t2", "validate", {}),
    ]


def test_anthropic_refusal():
    resp = claude_msg(
        [],
        "refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "Declined for policy reasons."},
    )
    r = AnthropicProvider(client=FakeAnthropic(resp)).complete("", [Message("user", parts=[TextPart("x")])], [])
    assert r.stop_reason == "refusal"
    assert "cyber" in r.detail and "Declined" in r.detail
    assert r.message.tool_calls == []


def test_anthropic_max_tokens():
    r = AnthropicProvider(client=FakeAnthropic(claude_msg([{"type": "text", "text": "trunc"}], "max_tokens"))).complete(
        "", [Message("user", parts=[TextPart("x")])], []
    )
    assert r.stop_reason == "max_tokens"


def test_anthropic_fallback_block_round_trips():
    content = [
        {
            "type": "fallback",
            "from": {"model": "claude-opus-5-5"},
            "to": {"model": "claude-opus-4-8"},
            "trigger": {"type": "refusal", "category": "cyber"},
        },
        {"type": "text", "text": "Answer from fallback."},
    ]
    try:
        resp = claude_msg(content, model="claude-opus-4-8")
    except Exception as exc:  # pragma: no cover - SDK shape drift
        pytest.skip(f"fallback block shape not accepted by this SDK: {exc}")
    r = AnthropicProvider(client=FakeAnthropic(resp)).complete("", [Message("user", parts=[TextPart("x")])], [])
    assert r.message.raw[0]["type"] == "fallback" and "from" in r.message.raw[0]
    assert "claude-opus-4-8" in (r.detail or "")


# --------------------------------------------------------------------------- Anthropic: errors


@pytest.mark.parametrize(
    "cls,status,needle",
    [
        ("AuthenticationError", 401, "ANTHROPIC_API_KEY"),
        ("NotFoundError", 404, "not found"),
        ("RateLimitError", 429, "rate limit"),
        ("InternalServerError", 500, "500"),
    ],
)
def test_anthropic_error_translation(cls, status, needle):
    exc = _status_error(getattr(anthropic, cls), status)
    p = AnthropicProvider(client=FakeAnthropic(exc=exc))
    with pytest.raises(ProviderError, match=needle):
        p.complete("", [Message("user", parts=[TextPart("x")])], [])


def test_anthropic_connection_error():
    exc = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    with pytest.raises(ProviderError, match="Could not reach"):
        AnthropicProvider(client=FakeAnthropic(exc=exc)).complete("", [Message("user", parts=[TextPart("x")])], [])


def test_anthropic_missing_credentials(monkeypatch, tmp_path):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    p = AnthropicProvider()  # constructing must not hard-fail
    with pytest.raises(ProviderError, match="(?i)credentials|ANTHROPIC_API_KEY"):
        p.complete("", [Message("user", parts=[TextPart("x")])], [])


# --------------------------------------------------------------------------- OpenAI


def test_openai_request_translation_and_image_hoisting():
    msgs = conversation()
    msgs[1] = Message(
        "assistant",
        parts=[TextPart("Let me look.")],
        tool_calls=[ToolCall("toolu_1", "render_preview", {"n": 2}), ToolCall("toolu_2", "validate", {})],
        raw=[{"type": "thinking"}],  # Claude raw must be ignored
        provider="anthropic",
    )
    fake = FakeOpenAI(oai_completion({"content": "ok"}))
    p = OpenAIProvider("gpt-test", client=fake)
    p.complete("SYSTEM", msgs, TOOLS)
    kw = fake.chat.completions.calls[0]
    assert kw["model"] == "gpt-test"
    assert kw["max_completion_tokens"] == 16000 and "max_tokens" not in kw
    assert kw["tools"][0] == {
        "type": "function",
        "function": {"name": "render_preview", "description": "Render a labelled preview.", "parameters": TOOLS[0].input_schema},
    }
    m = kw["messages"]
    assert m[0] == {"role": "system", "content": "SYSTEM"}
    assert m[1]["content"][1]["image_url"]["url"] == f"data:image/png;base64,{PNG_B64}"
    assert m[2]["tool_calls"][0]["function"] == {"name": "render_preview", "arguments": json.dumps({"n": 2})}
    assert m[3]["role"] == "tool" and m[3]["tool_call_id"] == "toolu_1"
    assert isinstance(m[3]["content"], str) and "rendered 2 frames" in m[3]["content"]
    assert m[4]["role"] == "tool" and m[4]["content"].startswith("ERROR")
    hoisted = m[5]
    assert hoisted["role"] == "user"
    assert "render_preview" in hoisted["content"][0]["text"]
    assert hoisted["content"][1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}}
    assert len(m) == 6


def test_openai_local_uses_max_tokens_and_kwargs_match_sdk():
    fake = FakeOpenAI(oai_completion({"content": "ok"}))
    p = OpenAIProvider("llama3.1", base_url="http://localhost:11434/v1", client=fake)
    assert p.name == "local"
    p.complete("s", conversation(), TOOLS)
    kw = fake.chat.completions.calls[0]
    assert kw["max_tokens"] == 16000 and "max_completion_tokens" not in kw
    real = openai.OpenAI(api_key="x")
    assert set(kw) <= set(inspect.signature(real.chat.completions.create).parameters)


def test_openai_response_tool_calls_and_invalid_json():
    resp = oai_completion(
        {
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "render_preview", "arguments": '{"n": 3}'}},
                {"id": "c2", "type": "function", "function": {"name": "validate", "arguments": "{not json"}},
                {"id": "c3", "type": "function", "function": {"name": "validate", "arguments": ""}},
            ],
        },
        finish_reason="tool_calls",
    )
    r = OpenAIProvider("m", client=FakeOpenAI(resp)).complete("", [Message("user", parts=[TextPart("x")])], TOOLS)
    assert r.stop_reason == "tool_use"
    args = [c.arguments for c in r.message.tool_calls]
    assert args == [{"n": 3}, {"_invalid_json": "{not json"}, {}]
    assert r.usage == {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 4}
    # raw keeps the original argument strings and is replayed verbatim
    fake = FakeOpenAI(oai_completion({"content": "ok"}))
    OpenAIProvider("m", client=fake).complete("", [Message("user", parts=[TextPart("x")]), r.message], TOOLS)
    replay = fake.chat.completions.calls[0]["messages"][1]
    assert replay["tool_calls"][1]["function"]["arguments"] == "{not json"


def test_openai_local_stop_with_tool_calls_is_tool_use():
    resp = oai_completion(
        {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "validate", "arguments": "{}"}}]},
        finish_reason="stop",
    )
    r = OpenAIProvider("m", base_url="http://x/v1", client=FakeOpenAI(resp)).complete("", [Message("user", parts=[TextPart("x")])], TOOLS)
    assert r.stop_reason == "tool_use"


@pytest.mark.parametrize(
    "finish,expected",
    [("stop", "end_turn"), ("length", "max_tokens"), ("content_filter", "refusal")],
)
def test_openai_finish_reasons(finish, expected):
    r = OpenAIProvider("m", client=FakeOpenAI(oai_completion({"content": "t"}, finish))).complete(
        "", [Message("user", parts=[TextPart("x")])], []
    )
    assert r.stop_reason == expected


def test_openai_wire_body_through_real_sdk():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=oai_completion({"content": "hi"}).model_dump(mode="json"))

    client = openai.OpenAI(
        api_key="local", base_url="http://localhost:11434/v1", http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
    )
    r = OpenAIProvider("qwen", base_url="http://localhost:11434/v1", client=client).complete("S", conversation(), TOOLS)
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["body"]["messages"][-1]["content"][1]["type"] == "image_url"
    assert r.message.parts[0].text == "hi"


@pytest.mark.parametrize(
    "cls,status,needle",
    [
        ("AuthenticationError", 401, "OPENAI_API_KEY"),
        ("NotFoundError", 404, "not found"),
        ("RateLimitError", 429, "Rate limited"),
        ("BadRequestError", 400, "rejected"),
    ],
)
def test_openai_error_translation(cls, status, needle):
    exc = _status_error(getattr(openai, cls), status)
    with pytest.raises(ProviderError, match=needle):
        OpenAIProvider("m", client=FakeOpenAI(exc=exc)).complete("", [Message("user", parts=[TextPart("x")])], [])


def test_openai_local_connection_error():
    exc = openai.APIConnectionError(request=httpx2.Request("POST", "http://localhost:11434/v1"))
    p = OpenAIProvider("m", base_url="http://localhost:11434/v1", client=FakeOpenAI(exc=exc))
    with pytest.raises(ProviderError, match="local model server running"):
        p.complete("", [Message("user", parts=[TextPart("x")])], [])


def test_openai_requires_model():
    with pytest.raises(ProviderError, match="--model"):
        OpenAIProvider("", client=FakeOpenAI())


# --------------------------------------------------------------------------- make_provider


@pytest.fixture
def clean_env(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_make_provider_autodetect_anthropic(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-test")
    clean_env.setenv("OPENAI_API_KEY", "sk-test")
    p = make_provider(None, None, None)
    assert isinstance(p, AnthropicProvider) and p.model == "claude-opus-5-5"


def test_make_provider_autodetect_openai(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "sk-test")
    with pytest.raises(ProviderError, match="--model"):
        make_provider(None, None, None)
    p = make_provider(None, "some-model", None)
    assert isinstance(p, OpenAIProvider) and p.name == "openai"


def test_make_provider_nothing_configured(clean_env):
    with pytest.raises(ProviderError) as ei:
        make_provider(None, None, None)
    msg = str(ei.value)
    assert "ANTHROPIC_API_KEY" in msg and "OPENAI_API_KEY" in msg and "--provider local" in msg


def test_make_provider_local(clean_env):
    with pytest.raises(ProviderError, match="--base-url"):
        make_provider("local", "llama3.1", None)
    with pytest.raises(ProviderError, match="--model"):
        make_provider("local", None, "http://localhost:11434/v1")
    p = make_provider("local", "llama3.1", "http://localhost:11434/v1")
    assert isinstance(p, OpenAIProvider) and p.name == "local" and p.base_url == "http://localhost:11434/v1"
    assert make_provider(None, "llama3.1", "http://localhost:11434/v1").name == "local"


def test_make_provider_unknown(clean_env):
    with pytest.raises(ProviderError, match="Unknown provider"):
        make_provider("gemini", None, None)
