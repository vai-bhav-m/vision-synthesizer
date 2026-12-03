"""The agent loop: model -> tool calls -> results -> model, until the model is done.

Tools come from Synthesizer's MCP server, run in-process. Two things differ
from an external MCP client like Claude Desktop:

- **Approval is the app's, not the model's.** When the model calls
  ``start_generation`` the loop asks the user through ``confirm`` and passes
  the user's answer as ``user_approved``, whatever the model put there.
- **Images are shown to the user.** Every image a tool returns is saved under
  ``<workspace>/previews/chat/<session>/`` and reported in an event, and is
  also given to the model so it can check the previews itself.

History is append-only (nothing is edited or dropped), which keeps provider
prompt caches valid and lets reasoning blocks be replayed unchanged. Preview
images are small (<= 480 px), so they stay cheap to keep.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..mcp_server import INSTRUCTIONS, build_server, stored_estimate
from ..workspace import Workspace
from .types import ImagePart, Message, Provider, ProviderError, TextPart, ToolCall, ToolResult, ToolSpec

MAX_STEPS = 40  # model calls per user message, a guard against runaway loops
APPROVAL_TOOL = "start_generation"

SYSTEM = INSTRUCTIONS + """
You are running inside Synthesizer's own chat app (terminal or local web page).
- Images returned by tools are shown to the user automatically; refer to them
  ("the overhead preview shows ...") instead of describing every detail.
- When you call start_generation, the app itself asks the user to confirm with the
  image count and estimated time; just call it once the user wants to go ahead.
  If they decline, ask what to change.
- Keep replies short and concrete. Ask one or two questions at a time.
"""

Event = dict[str, Any]
EventHandler = Callable[[Event], None]
Confirm = Callable[[dict], Awaitable[bool]]


def _tool_specs(tools) -> list[ToolSpec]:
    return [ToolSpec(t.name, t.description or "", t.input_schema) for t in tools]


class Agent:
    """One chat session. Use as ``async with Agent(...) as agent: await agent.send("...")``."""

    def __init__(self, provider: Provider, workspace: Workspace, confirm: Confirm,
                 on_event: EventHandler = lambda e: None, session: str | None = None):
        self.provider = provider
        self.ws = workspace
        self.confirm = confirm
        self.on_event = on_event
        self.session = session or time.strftime("%Y%m%d-%H%M%S")
        self.image_dir = workspace.root / "previews" / "chat" / self.session
        self.messages: list[Message] = []
        self.tools: list[ToolSpec] = []
        self.usage: dict[str, int] = {}
        self._client = None
        self._client_cm = None
        self._image_count = 0

    # ------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> "Agent":
        from mcp.client import Client

        self._client_cm = Client(build_server(self.ws))
        self._client = await self._client_cm.__aenter__()
        self.tools = _tool_specs((await self._client.list_tools()).tools)
        return self

    async def __aexit__(self, *exc) -> None:
        if self._client_cm is not None:
            await self._client_cm.__aexit__(*exc)
        self._client = self._client_cm = None

    # ----------------------------------------------------------------- turn
    async def send(self, text: str, images: list[ImagePart] | None = None) -> str:
        """Handle one user message; returns the assistant's final text."""
        import asyncio

        start = len(self.messages)
        self.messages.append(Message("user", parts=[TextPart(text), *(images or [])]))
        final = ""
        for _ in range(MAX_STEPS):
            try:  # provider SDKs are blocking; keep the event loop (web UI) responsive
                reply = await asyncio.get_running_loop().run_in_executor(
                    None, self.provider.complete, SYSTEM, list(self.messages), self.tools)
            except ProviderError as e:
                # roll back the whole turn so the history stays a valid conversation
                del self.messages[start:]
                self.on_event({"type": "error", "message": str(e)})
                self.on_event({"type": "turn_end", "usage": dict(self.usage)})
                return ""
            for k, v in reply.usage.items():
                self.usage[k] = self.usage.get(k, 0) + v
            msg = reply.message
            self.messages.append(msg)
            said = "".join(p.text for p in msg.parts if isinstance(p, TextPart)).strip()
            if said:
                final = said
                self.on_event({"type": "assistant_text", "text": said})
            if reply.stop_reason == "refusal":
                self.on_event({"type": "error", "message": f"the model declined: {reply.detail or 'no reason given'}"})
                break
            if not msg.tool_calls:
                if reply.stop_reason == "max_tokens":
                    self.on_event({"type": "error", "message": "the reply hit the output limit and was cut off"})
                break
            if reply.stop_reason == "max_tokens":
                # tool arguments may be cut off: don't run them, but answer every call
                # so the conversation stays valid, and let the model retry
                results = [ToolResult(c.id, [TextPart(
                    "Your reply hit the output limit, so this call's arguments may be incomplete "
                    "and it was not run. Retry with shorter arguments.")], True) for c in msg.tool_calls]
                self.on_event({"type": "error", "message": "reply cut off at the output limit; asking the model to retry"})
            else:
                results = [await self._run_tool(c) for c in msg.tool_calls]
            self.messages.append(Message("tool", results=results))
        else:
            self.on_event({"type": "error", "message": f"stopped after {MAX_STEPS} steps without finishing"})
        self.on_event({"type": "turn_end", "usage": dict(self.usage)})
        return final

    # ---------------------------------------------------------------- tools
    async def _run_tool(self, call: ToolCall) -> ToolResult:
        args = dict(call.arguments)
        self.on_event({"type": "tool_start", "id": call.id, "name": call.name, "arguments": args})
        if "_invalid_json" in args:
            return self._finish(call, [TextPart("tool arguments were not valid JSON; try again")], True)
        if call.name == APPROVAL_TOOL:
            approved = await self._ask_approval(args)
            if not approved:
                return self._finish(call, [TextPart(
                    "The user declined to start generation. Ask what they want to change.")], True)
            args["user_approved"] = True
        else:
            args.pop("user_approved", None)

        async def progress(done: float, total: float | None, message: str | None) -> None:
            self.on_event({"type": "tool_progress", "id": call.id, "name": call.name,
                           "done": done, "total": total, "message": message})

        try:
            res = await self._client.call_tool(call.name, args, progress_callback=progress)
        except Exception as e:  # transport-level failure: report to the model, keep chatting
            return self._finish(call, [TextPart(f"tool failed: {e}")], True)
        parts: list = []
        for c in res.content:
            if c.type == "text":
                parts.append(TextPart(c.text))
            elif c.type == "image":
                parts.append(ImagePart(base64.b64decode(c.data), c.mime_type or "image/png"))
        return self._finish(call, parts or [TextPart("(no output)")], bool(res.is_error))

    def _finish(self, call: ToolCall, parts: list, is_error: bool) -> ToolResult:
        paths = []
        for p in parts:
            if isinstance(p, ImagePart):
                self.image_dir.mkdir(parents=True, exist_ok=True)
                self._image_count += 1
                ext = "jpg" if "jpeg" in p.media_type else "png"
                path = self.image_dir / f"{self._image_count:03d}_{call.name}.{ext}"
                path.write_bytes(p.data)
                paths.append(str(path))
        text = "\n".join(p.text for p in parts if isinstance(p, TextPart))
        self.on_event({"type": "tool_end", "id": call.id, "name": call.name, "is_error": is_error,
                       "text": text, "images": paths})
        return ToolResult(call.id, parts, is_error)

    async def _ask_approval(self, args: dict) -> bool:
        name = args.get("spec_name", "")
        request: dict = {"spec_name": name, "num_frames": args.get("num_frames")}
        try:
            spec = self.ws.load_spec(name)
            frames = args.get("num_frames") or spec.num_frames
            est = stored_estimate(self.ws, spec, frames)
            request.update({
                "num_frames": frames, "cameras": len(spec.cameras), "images": frames * len(spec.cameras),
                "output_dir": str(spec.output_dir), "estimated_time": est["human"] if est else None,
            })
        except Exception as e:  # let the tool itself report bad names; still ask
            request["note"] = str(e)
        self.on_event({"type": "approval_request", **request})
        ok = bool(await self.confirm(request))
        self.on_event({"type": "approval_result", "approved": ok, "spec_name": name})
        return ok


def transcript(messages: list[Message]) -> list[dict]:
    """JSON-friendly view of a conversation (images summarised), for saving or debugging."""
    out = []
    for m in messages:
        out.append({
            "role": m.role,
            "text": "".join(p.text for p in m.parts if isinstance(p, TextPart)),
            "images": sum(isinstance(p, ImagePart) for p in m.parts)
                      + sum(isinstance(p, ImagePart) for r in m.results for p in r.parts),
            "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in m.tool_calls],
            "results": [{"call_id": r.call_id, "is_error": r.is_error} for r in m.results],
        })
    return out


def save_transcript(path: Path, messages: list[Message]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(transcript(messages), indent=1))
