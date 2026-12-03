"""Provider-neutral conversation types for the built-in assistant.

The agent loop only speaks these types. Each provider adapter translates
them to and from its own API. Assistant messages also keep the provider's
raw content (``raw``) so an adapter can replay its own turns byte-for-byte
(Claude, for example, requires thinking blocks to be passed back unchanged);
an adapter must ignore ``raw`` written by a different provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, Union


@dataclass
class TextPart:
    text: str


@dataclass
class ImagePart:
    data: bytes  # encoded image bytes
    media_type: str = "image/png"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    call_id: str
    parts: list[Union[TextPart, ImagePart]]
    is_error: bool = False


@dataclass
class Message:
    """One conversation turn.

    - role "user": ``parts`` are TextPart/ImagePart.
    - role "assistant": ``parts`` are TextPart, ``tool_calls`` the requested calls,
      ``raw`` the provider-native content and ``provider`` who wrote it.
    - role "tool": ``results`` answer every tool call of the previous assistant turn.
    """

    role: Literal["user", "assistant", "tool"]
    parts: list[Union[TextPart, ImagePart]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)
    raw: Any = None
    provider: str | None = None


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]  # JSON schema of the arguments


@dataclass
class ModelReply:
    message: Message  # role "assistant"
    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "refusal", "other"]
    usage: dict[str, int] = field(default_factory=dict)  # input_tokens, output_tokens, ...
    detail: str | None = None  # e.g. refusal explanation


class ProviderError(RuntimeError):
    """Raised by adapters with a message a user can act on (bad key, unknown model, ...)."""


class Provider(Protocol):
    name: str  # "anthropic" | "openai" | ...
    model: str

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        """One model call. Must not mutate ``messages``."""
        ...
