"""A scripted stand-in for an LLM, for tests and offline demos.

Each step is either text, a tool call, or a function of the conversation so
far (to react to tool results). When the script runs out it says so and ends
the turn.
"""

from __future__ import annotations

from typing import Callable, Union

from .types import Message, ModelReply, TextPart, ToolCall, ToolSpec

Step = Union[str, tuple[str, dict], Callable[[list[Message]], "Step"], list]


class ScriptedProvider:
    name = "scripted"

    def __init__(self, steps: list[Step], model: str = "scripted"):
        self.steps = list(steps)
        self.model = model
        self.calls: list[dict] = []  # what the loop sent, for assertions

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        self.calls.append({"system": system, "messages": list(messages), "tools": [t.name for t in tools]})
        step: Step = self.steps.pop(0) if self.steps else "(script finished)"
        while callable(step):
            step = step(messages)
        items = step if isinstance(step, list) else [step]
        parts, calls = [], []
        for item in items:
            if isinstance(item, str):
                parts.append(TextPart(item))
            else:
                name, args = item
                calls.append(ToolCall(f"call_{len(self.calls)}_{len(calls)}", name, args))
        msg = Message("assistant", parts=parts, tool_calls=calls, provider=self.name)
        return ModelReply(msg, "tool_use" if calls else "end_turn", {"input_tokens": 10, "output_tokens": 5})
