"""LLM provider adapters for the built-in assistant.

Each adapter translates the provider-neutral types in :mod:`synthesizer.agent.types`
to one vendor API and back:

- :class:`AnthropicProvider` - Claude via the official ``anthropic`` SDK (Messages API).
- :class:`OpenAIProvider` - OpenAI Chat Completions via the official ``openai`` SDK; with
  ``base_url`` it also drives OpenAI-compatible local servers (Ollama, vLLM, LM Studio).

Both SDKs are optional dependencies and are imported lazily, so the core package works
without them. :func:`make_provider` picks and builds an adapter from CLI-style options.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

from .types import (
    ImagePart,
    Message,
    ModelReply,
    ProviderError,
    TextPart,
    ToolCall,
    ToolResult,
    ToolSpec,
)

ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"

# Server-side refusal fallback ("fallbacks": "default") is available on these models.
# Other models (e.g. Haiku) must not receive the parameter.
_ANTHROPIC_FALLBACK_MODELS = frozenset(
    {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}
)
_ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"

_INSTALL_HINT = "pip install 'synthesizer-cv[{extra}]'  (or pip install 'synthesizer-cv[assistant]' for all providers)"


def _b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")


def _parts_text(parts: list[TextPart | ImagePart]) -> str:
    return "\n".join(p.text for p in parts if isinstance(p, TextPart))


def _parts_images(parts: list[TextPart | ImagePart]) -> list[ImagePart]:
    return [p for p in parts if isinstance(p, ImagePart)]


# --------------------------------------------------------------------------- Anthropic


class AnthropicProvider:
    """Claude through the official ``anthropic`` SDK.

    - Thinking is left at the model default (always-on adaptive thinking for
      ``claude-opus-5-5``); pass ``thinking={"type": "adaptive", ...}`` to override.
    - ``effort`` goes to ``output_config={"effort": ...}`` only when set.
    - ``fallbacks``: ``None`` = on for models that support server-side refusal
      fallback; ``True``/``False`` force it; a list is sent as the explicit array form.
    - Assistant turns are stored in ``Message.raw`` as the exact block dicts the SDK
      would send for ``response.content`` and replayed unchanged (thinking and
      fallback blocks round-trip).
    """

    name = "anthropic"

    def __init__(
        self,
        model: str = ANTHROPIC_DEFAULT_MODEL,
        api_key: str | None = None,
        max_tokens: int = 16000,
        effort: str | None = None,
        client: Any = None,
        *,
        fallbacks: bool | list[dict[str, Any]] | None = None,
        thinking: dict[str, Any] | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - exercised only without the SDK
            raise ProviderError(
                "The Anthropic SDK is not installed. " + _INSTALL_HINT.format(extra="anthropic")
            ) from exc
        self._sdk = anthropic
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.thinking = thinking
        if fallbacks is None:
            fallbacks = model in _ANTHROPIC_FALLBACK_MODELS
        self.fallbacks = fallbacks
        if client is None:
            # No key -> let the SDK resolve ANTHROPIC_AUTH_TOKEN / `ant auth login`
            # profiles itself; a failure there is translated in complete().
            kwargs: dict[str, Any] = {}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            try:
                client = anthropic.Anthropic(**kwargs)
            except Exception as exc:
                raise ProviderError(f"Could not create the Anthropic client: {exc}") from exc
        self.client = client

    # ---- request translation -------------------------------------------------

    def build_request(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        """The keyword arguments for ``messages.create`` (without the beta-only ones)."""
        req: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._convert_messages(messages),
            # Automatic prompt caching: caches up to the last cacheable block, so each
            # loop iteration re-reads the previous prefix.
            "cache_control": {"type": "ephemeral"},
        }
        if system:
            req["system"] = system
        if tools:
            req["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools
            ]
            req["tool_choice"] = {"type": "auto"}  # forced any/tool is rejected on current models
        if self.effort:
            req["output_config"] = {"effort": self.effort}
        if self.thinking is not None:
            req["thinking"] = self.thinking
        return req

    def _convert_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "assistant":
                content = self._assistant_blocks(msg)
                role = "assistant"
            elif msg.role == "tool":
                content = [self._tool_result_block(r) for r in msg.results]
                role = "user"
            else:
                content = [self._user_block(p) for p in msg.parts]
                role = "user"
            if not content:
                content = [{"type": "text", "text": "(empty)"}]
            # Merge consecutive same-role turns (e.g. tool results followed by a user
            # note) so all tool_result blocks sit together in one user message.
            if out and out[-1]["role"] == role:
                out[-1]["content"] = out[-1]["content"] + content
            else:
                out.append({"role": role, "content": content})
        return out

    @staticmethod
    def _user_block(part: TextPart | ImagePart) -> dict[str, Any]:
        if isinstance(part, ImagePart):
            return {
                "type": "image",
                "source": {"type": "base64", "media_type": part.media_type, "data": _b64(part.data)},
            }
        return {"type": "text", "text": part.text}

    def _tool_result_block(self, result: ToolResult) -> dict[str, Any]:
        content = [self._user_block(p) for p in result.parts if not (isinstance(p, TextPart) and not p.text)]
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": result.call_id,
            "content": content or [{"type": "text", "text": "(no output)"}],
        }
        if result.is_error:
            block["is_error"] = True
        return block

    def _assistant_blocks(self, msg: Message) -> list[dict[str, Any]]:
        if msg.provider == self.name and isinstance(msg.raw, list):
            return [dict(b) for b in msg.raw]  # replay unchanged (shallow copy: don't mutate history)
        blocks: list[dict[str, Any]] = [{"type": "text", "text": p.text} for p in msg.parts if isinstance(p, TextPart) and p.text]
        blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in msg.tool_calls]
        return blocks

    # ---- response translation ------------------------------------------------

    @staticmethod
    def _dump_block(block: Any) -> dict[str, Any]:
        # Same serialisation the SDK applies when response.content is passed back.
        return block.model_dump(
            mode="json", by_alias=True, exclude_unset=True, exclude=getattr(block, "__api_exclude__", None)
        )

    def parse_response(self, response: Any) -> ModelReply:
        blocks = [self._dump_block(b) for b in response.content]
        # After a mid-output fallback, thinking/tool_use blocks before the last
        # `fallback` block belong to the declined model and must not be echoed.
        last_fb = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
        if last_fb >= 0:
            drop = {"thinking", "redacted_thinking", "tool_use"}
            blocks = [b for i, b in enumerate(blocks) if i >= last_fb or b.get("type") not in drop]

        stop = response.stop_reason
        if stop == "refusal":
            # Never run a refused turn's tools; drop them so the replay stays valid.
            blocks = [b for b in blocks if b.get("type") != "tool_use"]

        parts = [TextPart(b["text"]) for b in blocks if b.get("type") == "text" and b.get("text")]
        calls = [
            ToolCall(id=b["id"], name=b["name"], arguments=dict(b.get("input") or {}))
            for b in blocks
            if b.get("type") == "tool_use"
        ]

        detail = None
        if stop == "refusal":
            reason = "refusal"
            sd = getattr(response, "stop_details", None)
            if sd is not None:
                cat = getattr(sd, "category", None)
                expl = getattr(sd, "explanation", None)
                detail = ": ".join(x for x in (cat, expl) if x) or None
            detail = detail or "The model declined this request."
        elif stop in ("end_turn", "stop_sequence"):
            reason = "end_turn"
        elif stop == "tool_use":
            reason = "tool_use"
        elif stop in ("max_tokens", "model_context_window_exceeded"):
            reason = "max_tokens"
        else:
            reason = "other"
        if calls and reason == "end_turn":
            reason = "tool_use"
        if last_fb >= 0 and detail is None:
            detail = f"served by fallback model {getattr(response, 'model', '?')}"

        usage: dict[str, int] = {}
        u = getattr(response, "usage", None)
        for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            val = getattr(u, key, None) if u is not None else None
            if isinstance(val, int):
                usage[key] = val

        message = Message(role="assistant", parts=parts, tool_calls=calls, raw=blocks, provider=self.name)
        return ModelReply(message=message, stop_reason=reason, usage=usage, detail=detail)

    # ---- call ----------------------------------------------------------------

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        req = self.build_request(system, messages, tools)
        try:
            if self.fallbacks:
                fb = "default" if self.fallbacks is True else self.fallbacks
                response = self.client.beta.messages.create(**req, betas=[_ANTHROPIC_FALLBACK_BETA], fallbacks=fb)
            else:
                response = self.client.messages.create(**req)
        except Exception as exc:
            raise self._translate_error(exc) from exc
        return self.parse_response(response)

    def _translate_error(self, exc: Exception) -> Exception:
        a = self._sdk
        msg = getattr(exc, "message", None) or str(exc)
        if isinstance(exc, a.AuthenticationError):
            return ProviderError(
                "ANTHROPIC_API_KEY missing or invalid. Set ANTHROPIC_API_KEY or run `ant auth login`. "
                f"({msg})"
            )
        if isinstance(exc, a.PermissionDeniedError):
            return ProviderError(f"Your Anthropic credentials are not allowed to use model '{self.model}'. ({msg})")
        if isinstance(exc, a.NotFoundError):
            return ProviderError(f"Anthropic model '{self.model}' not found - check --model. ({msg})")
        if isinstance(exc, a.RateLimitError):
            return ProviderError(f"Anthropic rate limit hit; wait a moment and retry. ({msg})")
        if isinstance(exc, a.BadRequestError):
            return ProviderError(f"Anthropic rejected the request: {msg}")
        if isinstance(exc, a.APIStatusError):
            return ProviderError(f"Anthropic API error {exc.status_code}: {msg}")
        if isinstance(exc, a.APIConnectionError):
            return ProviderError(f"Could not reach the Anthropic API (network/timeout): {msg}")
        if isinstance(exc, TypeError) and "authentication" in str(exc).lower():
            # Raised by the SDK when it finds no API key, auth token or profile.
            return ProviderError(
                "No Anthropic credentials found. Set ANTHROPIC_API_KEY or run `ant auth login`."
            )
        if isinstance(exc, a.AnthropicError):
            return ProviderError(f"Anthropic SDK error: {msg}")
        return exc


# --------------------------------------------------------------------------- OpenAI


class OpenAIProvider:
    """OpenAI Chat Completions (function calling) through the official ``openai`` SDK.

    With ``base_url`` it targets OpenAI-compatible servers (Ollama
    ``http://localhost:11434/v1``, vLLM, LM Studio); the API key may then be any string.
    Tool messages can only carry text, so images returned by tools are sent in one
    extra ``user`` message right after the tool messages.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 16000,
        client: Any = None,
        *,
        name: str | None = None,
    ) -> None:
        try:
            import openai
        except ImportError as exc:  # pragma: no cover
            raise ProviderError(
                "The OpenAI SDK is not installed. " + _INSTALL_HINT.format(extra="openai")
            ) from exc
        if not model:
            raise ProviderError("OpenAI-style providers need a model name: pass --model <name>.")
        self._sdk = openai
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.name = name or ("local" if base_url else "openai")
        if client is None:
            if base_url and not api_key:
                api_key = os.environ.get("OPENAI_API_KEY") or "local"
            kwargs: dict[str, Any] = {}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            try:
                client = openai.OpenAI(**kwargs)
            except openai.OpenAIError as exc:
                raise ProviderError(
                    "OPENAI_API_KEY is not set. Export it, or use --provider local --base-url ... for a local server. "
                    f"({exc})"
                ) from exc
        self.client = client

    # ---- request translation -------------------------------------------------

    def build_request(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        req: dict[str, Any] = {"model": self.model, "messages": self._convert_messages(system, messages)}
        # Official OpenAI models want max_completion_tokens (max_tokens is deprecated and
        # rejected by reasoning models); compatible local servers understand max_tokens.
        if self.base_url:
            req["max_tokens"] = self.max_tokens
        else:
            req["max_completion_tokens"] = self.max_tokens
        if tools:
            req["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
                }
                for t in tools
            ]
        return req

    @staticmethod
    def _data_url(img: ImagePart) -> dict[str, Any]:
        return {"type": "image_url", "image_url": {"url": f"data:{img.media_type};base64,{_b64(img.data)}"}}

    def _convert_messages(self, system: str, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})
        call_names: dict[str, str] = {}
        for msg in messages:
            if msg.role == "user":
                images = _parts_images(msg.parts)
                if not images:
                    out.append({"role": "user", "content": _parts_text(msg.parts)})
                else:
                    content: list[dict[str, Any]] = [
                        {"type": "text", "text": p.text} if isinstance(p, TextPart) else self._data_url(p)
                        for p in msg.parts
                    ]
                    out.append({"role": "user", "content": content})
            elif msg.role == "assistant":
                for c in msg.tool_calls:
                    call_names[c.id] = c.name
                if msg.provider in ("openai", "local") and isinstance(msg.raw, dict):
                    out.append(dict(msg.raw))
                    continue
                entry: dict[str, Any] = {"role": "assistant", "content": _parts_text(msg.parts) or None}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in msg.tool_calls
                    ]
                elif entry["content"] is None:
                    entry["content"] = ""
                out.append(entry)
            else:  # tool
                hoisted: list[tuple[ToolResult, list[ImagePart]]] = []
                for r in msg.results:
                    text = _parts_text(r.parts)
                    images = _parts_images(r.parts)
                    if r.is_error:
                        text = f"ERROR: {text}" if text else "ERROR"
                    if images:
                        note = f"[{len(images)} image(s) from this tool call are attached in the next user message]"
                        text = f"{text}\n{note}" if text else note
                        hoisted.append((r, images))
                    out.append({"role": "tool", "tool_call_id": r.call_id, "content": text or "(no output)"})
                if hoisted:
                    content = []
                    for r, images in hoisted:
                        label = call_names.get(r.call_id, "tool")
                        content.append(
                            {"type": "text", "text": f"Image(s) returned by tool call {label} (id {r.call_id}):"}
                        )
                        content += [self._data_url(i) for i in images]
                    out.append({"role": "user", "content": content})
        return out

    # ---- response translation ------------------------------------------------

    def parse_response(self, response: Any) -> ModelReply:
        if not getattr(response, "choices", None):
            raise ProviderError(f"{self.name} returned no choices for model '{self.model}'.")
        choice = response.choices[0]
        msg = choice.message
        text = msg.content or ""
        parts = [TextPart(text)] if text else []
        calls: list[ToolCall] = []
        raw_calls: list[dict[str, Any]] = []
        for tc in msg.tool_calls or []:
            fn = getattr(tc, "function", None)
            if fn is None:  # non-function (custom) tool calls are not used here
                continue
            raw_args = fn.arguments or ""
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except ValueError:
                args = {"_invalid_json": raw_args}
            calls.append(ToolCall(id=tc.id, name=fn.name, arguments=args))
            raw_calls.append(
                {"id": tc.id, "type": "function", "function": {"name": fn.name, "arguments": raw_args}}
            )

        raw: dict[str, Any] = {"role": "assistant", "content": text or (None if raw_calls else "")}
        if raw_calls:
            raw["tool_calls"] = raw_calls

        refusal = getattr(msg, "refusal", None)
        finish = choice.finish_reason
        detail = None
        if refusal:
            reason, detail = "refusal", refusal
        elif finish == "content_filter":
            reason, detail = "refusal", "Response blocked by the provider's content filter."
        elif finish == "length":
            reason = "max_tokens"
        elif calls or finish in ("tool_calls", "function_call"):
            reason = "tool_use"  # some local servers report "stop" even with tool calls
        elif finish == "stop":
            reason = "end_turn"
        else:
            reason = "other"
        if reason == "refusal":
            calls = []
            raw.pop("tool_calls", None)
            if raw["content"] is None:
                raw["content"] = ""

        usage: dict[str, int] = {}
        u = getattr(response, "usage", None)
        if u is not None:
            if isinstance(getattr(u, "prompt_tokens", None), int):
                usage["input_tokens"] = u.prompt_tokens
            if isinstance(getattr(u, "completion_tokens", None), int):
                usage["output_tokens"] = u.completion_tokens
            details = getattr(u, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", None) if details is not None else None
            if isinstance(cached, int):
                usage["cache_read_input_tokens"] = cached

        message = Message(role="assistant", parts=parts, tool_calls=calls, raw=raw, provider=self.name)
        return ModelReply(message=message, stop_reason=reason, usage=usage, detail=detail)

    # ---- call ----------------------------------------------------------------

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        req = self.build_request(system, messages, tools)
        try:
            response = self.client.chat.completions.create(**req)
        except Exception as exc:
            raise self._translate_error(exc) from exc
        return self.parse_response(response)

    def _translate_error(self, exc: Exception) -> Exception:
        o = self._sdk
        msg = getattr(exc, "message", None) or str(exc)
        local = self.name == "local"
        where = f"the server at {self.base_url}" if self.base_url else "OpenAI"
        if isinstance(exc, o.AuthenticationError):
            if local:
                return ProviderError(f"{where} rejected the API key; pass the key it expects. ({msg})")
            return ProviderError(f"OPENAI_API_KEY missing or invalid. ({msg})")
        if isinstance(exc, o.PermissionDeniedError):
            return ProviderError(f"Not allowed to use model '{self.model}' on {where}. ({msg})")
        if isinstance(exc, o.NotFoundError):
            hint = f" (for Ollama: `ollama pull {self.model}`)" if local else ""
            return ProviderError(f"Model '{self.model}' not found on {where}{hint}. ({msg})")
        if isinstance(exc, o.RateLimitError):
            return ProviderError(f"Rate limited by {where}; wait and retry. ({msg})")
        if isinstance(exc, o.BadRequestError):
            return ProviderError(f"{where} rejected the request: {msg}")
        if isinstance(exc, o.APIStatusError):
            return ProviderError(f"{where} returned HTTP {exc.status_code}: {msg}")
        if isinstance(exc, o.APIConnectionError):
            if local:
                return ProviderError(f"Could not connect to {self.base_url} - is the local model server running? ({msg})")
            return ProviderError(f"Could not reach the OpenAI API (network/timeout): {msg}")
        if isinstance(exc, o.OpenAIError):
            return ProviderError(f"OpenAI SDK error: {msg}")
        return exc


# --------------------------------------------------------------------------- factory

_NO_PROVIDER_HELP = (
    "No LLM provider configured. Choose one of:\n"
    "  - Anthropic: export ANTHROPIC_API_KEY=...  (or --provider anthropic after `ant auth login`)\n"
    "  - OpenAI:    export OPENAI_API_KEY=... and pass --provider openai --model <name>\n"
    "  - Local:     --provider local --base-url http://localhost:11434/v1 --model <name>  (Ollama, vLLM, LM Studio)"
)


def make_provider(name: str | None, model: str | None, base_url: str | None):
    """Build a provider from CLI options.

    ``name`` is "anthropic", "openai", "local" or None (auto-detect: a ``base_url``
    means local, then ANTHROPIC_API_KEY -> anthropic, then OPENAI_API_KEY -> openai).
    """
    if name is None:
        if base_url:
            name = "local"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            name = "anthropic"
        elif os.environ.get("OPENAI_API_KEY"):
            name = "openai"
        else:
            raise ProviderError(_NO_PROVIDER_HELP)
    name = name.lower()
    if name == "anthropic":
        return AnthropicProvider(model=model or ANTHROPIC_DEFAULT_MODEL, base_url=base_url)
    if name == "openai":
        if not model:
            raise ProviderError("--provider openai needs --model <name> (e.g. the OpenAI model you want to use).")
        return OpenAIProvider(model=model, base_url=base_url, name="openai")
    if name == "local":
        if not base_url:
            raise ProviderError(
                "--provider local needs --base-url, e.g. http://localhost:11434/v1 (Ollama), "
                "http://localhost:8000/v1 (vLLM) or http://localhost:1234/v1 (LM Studio)."
            )
        if not model:
            raise ProviderError("--provider local needs --model <name> (a model your local server has loaded).")
        return OpenAIProvider(model=model, base_url=base_url, name="local")
    raise ProviderError(f"Unknown provider '{name}'. Use one of: anthropic, openai, local.")
