"""Agent loop + terminal chat with a scripted model against the real MCP tools."""

from __future__ import annotations

import asyncio
import json

import pytest
import yaml

from synthesizer.agent.loop import Agent
from synthesizer.agent.scripted import ScriptedProvider
from synthesizer.agent.terminal import TerminalUI, chat
from synthesizer.agent.types import ImagePart, ProviderError, TextPart
from synthesizer.workspace import Workspace, content_hash

SPEC = {
    "name": "tiny", "num_frames": 3,
    "objects": [{"name": "box", "category": "box", "source": {"primitive": "box"}, "size": 0.05}],
    "cameras": [{"name": "top", "type": "fixed", "position": [0, 0, 0.6]}],
}


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "ws")


def run_agent(ws, provider, messages, confirm=None):
    events = []

    async def default_confirm(req):
        return False

    async def main():
        async with Agent(provider, ws, confirm or default_confirm, events.append, session="t") as a:
            for m in messages:
                await a.send(m)
            return a

    return asyncio.run(main()), events


def test_tool_round_trip(ws):
    def check_result(messages):
        tool_msg = messages[-1]
        assert tool_msg.role == "tool"
        text = tool_msg.results[0].parts[0].text
        return f"I found templates: {', '.join(sorted(json.loads(text)))}"

    p = ScriptedProvider([["Let me look.", ("list_templates", {})], check_result])
    agent, events = run_agent(ws, p, ["what templates are there?"])
    types = [e["type"] for e in events]
    assert types == ["assistant_text", "tool_start", "tool_end", "assistant_text", "turn_end"]
    assert "bin_picking" in events[3]["text"]
    assert "start_generation" in p.calls[0]["tools"] and "estimate_time" in p.calls[0]["tools"]
    assert "chat app" in p.calls[0]["system"]
    assert [m.role for m in agent.messages] == ["user", "assistant", "tool", "assistant"]
    assert agent.usage == {"input_tokens": 20, "output_tokens": 10}


def test_tool_errors_go_back_to_the_model(ws):
    p = ScriptedProvider([("read_spec", {"name": "missing"}), "That spec doesn't exist."])
    agent, events = run_agent(ws, p, ["read missing"])
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["is_error"]
    assert agent.messages[2].results[0].is_error


def _save_and_preview(ws):
    """Save the spec through the real tool path and fake a finished preview."""
    spec = ws.parse_spec(yaml.safe_dump(SPEC))
    ws.spec_path("tiny").write_text(yaml.safe_dump(SPEC))
    d = ws.root / "previews" / content_hash(spec)
    d.mkdir(parents=True)
    (d / "_preview_ok.json").write_text("{}")
    timing = {"kind": "preview", "cameras": {"top": {"seconds": 2.0, "work": 640 * 480 * 64}},
              "scene_layout_s": 0.1, "view_layout_s": None, "startup_s": 1, "frame_overhead_s": 0}
    (d / "_timing.json").write_text(json.dumps(timing))


def test_generation_needs_the_users_yes(ws, fake_job):
    _save_and_preview(ws)
    asked = []

    async def deny(req):
        asked.append(req)
        return False

    # the model claims approval; the app still asks, and the user says no
    p = ScriptedProvider([("start_generation", {"spec_name": "tiny", "user_approved": True}), "OK, not started."])
    agent, events = run_agent(ws, p, ["go"], deny)
    assert asked and asked[0]["images"] == 3 and asked[0]["estimated_time"].startswith("about")
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["is_error"] and "declined" in end["text"]
    assert fake_job.calls == []


def test_generation_starts_after_yes(ws, fake_job):
    _save_and_preview(ws)

    async def allow(req):
        return True

    # the model forgot user_approved; the app's yes is what counts
    p = ScriptedProvider([("start_generation", {"spec_name": "tiny"}), "Started."])
    agent, events = run_agent(ws, p, ["go"], allow)
    end = next(e for e in events if e["type"] == "tool_end")
    assert not end["is_error"], end["text"]
    assert json.loads(end["text"])["state"] in ("running", "finished")
    assert len(fake_job.calls) == 1
    assert [e["type"] for e in events][:2] == ["tool_start", "approval_request"]


def test_provider_error_rolls_back_turn(ws):
    class Boom(ScriptedProvider):
        def complete(self, *a):
            if len(self.calls) >= 1:
                raise ProviderError("ANTHROPIC_API_KEY missing or invalid")
            return super().complete(*a)

    p = Boom([("list_templates", {})])
    agent, events = run_agent(ws, p, ["hi"])
    assert agent.messages == []  # whole turn rolled back
    assert any(e["type"] == "error" and "API_KEY" in e["message"] for e in events)
    assert events[-1]["type"] == "turn_end"


def test_images_saved_and_given_to_model(ws, monkeypatch):
    import base64

    import synthesizer.agent.loop as loop_mod

    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")

    class Img:
        type, data, mime_type = "image", base64.b64encode(png).decode(), "image/png"

    class Txt:
        type, text = "text", '{"ok": true}'

    class Res:
        content, is_error = [Txt(), Img()], False

    async def fake_call(self, name, args, progress_callback=None):
        await progress_callback(1, 2, "rendering")
        return Res()

    p = ScriptedProvider([("render_preview", {"spec_name": "x"}), "Looks good."])
    events = []

    async def main():
        async with Agent(p, ws, lambda r: None, events.append, session="img") as a:
            monkeypatch.setattr(type(a._client), "call_tool", fake_call)
            await a.send("preview")
            return a

    agent = asyncio.run(main())
    end = next(e for e in events if e["type"] == "tool_end")
    assert len(end["images"]) == 1 and open(end["images"][0], "rb").read() == png
    assert any(e["type"] == "tool_progress" for e in events)
    parts = agent.messages[2].results[0].parts
    assert isinstance(parts[1], ImagePart) and parts[1].data == png  # the model sees it too


def test_terminal_chat(ws, fake_job):
    _save_and_preview(ws)
    inputs = iter(["/help", "start it please", "y", "/usage", "/quit"])
    out = []
    ui = TerminalUI(input_fn=lambda prompt: next(inputs), print_fn=out.append)
    p = ScriptedProvider([("start_generation", {"spec_name": "tiny"}), "Generation started."])
    asyncio.run(chat(p, ws, ui))
    text = "\n".join(out)
    assert "Start generating 'tiny': 3 images" in text
    assert "estimated time: about" in text
    assert "✓ start_generation" in text and "Generation started." in text
    assert "tokens:" in text
    assert len(fake_job.calls) == 1
    assert (ws.root / "previews" / "chat").is_dir()


def test_cut_off_tool_calls_are_answered_not_run(ws, fake_job):
    from synthesizer.agent.types import Message, ModelReply, ToolCall

    class CutOff(ScriptedProvider):
        def complete(self, system, messages, tools):
            if not self.calls:
                self.calls.append({})
                msg = Message("assistant", tool_calls=[ToolCall("c1", "save_spec", {"name": "x"})], provider="scripted")
                return ModelReply(msg, "max_tokens", {})
            return super().complete(system, messages, tools)

    p = CutOff(["Retrying."])
    agent, events = run_agent(ws, p, ["make a spec"])
    assert not any(e["type"] == "tool_start" for e in events)
    tool_msg = agent.messages[2]
    assert tool_msg.role == "tool" and tool_msg.results[0].is_error and tool_msg.results[0].call_id == "c1"
    assert agent.messages[-1].parts[0].text == "Retrying."
