"""`synth chat`: the assistant in a terminal.

Preview images are saved under ``<workspace>/previews/chat/<session>/`` and
their paths printed; ``open_images`` also opens them in the system viewer.
Starting a generation always goes through a y/N prompt here, never the model.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from typing import Callable

from ..workspace import Workspace
from .loop import Agent, save_transcript
from .types import Provider

HELP = "commands: /help  /usage  /save  /quit   (Ctrl+D also quits)"


def open_file(path: str) -> None:
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def _short(args: dict, limit: int = 90) -> str:
    text = ", ".join(f"{k}={json.dumps(v)[:40]}" for k, v in args.items() if k != "spec_yaml")
    if "spec_yaml" in args:
        text = (text + ", " if text else "") + "spec_yaml=…"
    return text if len(text) <= limit else text[: limit - 1] + "…"


class TerminalUI:
    def __init__(self, input_fn: Callable[[str], str] = input, print_fn: Callable[[str], None] = print,
                 open_images: bool = False, width: int = 88):
        self.input_fn = input_fn
        self.print = print_fn
        self.open_images = open_images
        self.width = width
        self._last_progress: dict[str, str] = {}

    def on_event(self, e: dict) -> None:
        t = e["type"]
        if t == "assistant_text":
            self.print("")
            for para in e["text"].split("\n"):
                self.print(textwrap.fill(para, self.width) if para.strip() else "")
        elif t == "tool_start":
            self.print(f"  · {e['name']}({_short(e['arguments'])})")
        elif t == "tool_progress":
            msg = e.get("message") or ""
            if e.get("total"):
                msg = f"{int(e['done'])}/{int(e['total'])} {msg}".strip()
            if msg and self._last_progress.get(e["id"]) != msg:
                self._last_progress[e["id"]] = msg
                self.print(f"      {msg}")
        elif t == "tool_end":
            mark = "✗" if e["is_error"] else "✓"
            line = f"  {mark} {e['name']}"
            if e["is_error"]:
                line += ": " + e["text"].strip().splitlines()[0][:160] if e["text"].strip() else ""
            self.print(line)
            for p in e["images"]:
                self.print(f"      image: {p}")
                if self.open_images:
                    open_file(p)
        elif t == "error":
            self.print(f"  ! {e['message']}")

    async def confirm(self, r: dict) -> bool:
        what = f"{r.get('images', '?')} images ({r.get('num_frames', '?')} frames x {r.get('cameras', '?')} cameras)"
        lines = [f"", f"Start generating '{r.get('spec_name')}': {what}",
                 f"  into {r.get('output_dir', '?')}"]
        if r.get("estimated_time"):
            lines.append(f"  estimated time: {r['estimated_time']}")
        for line in lines:
            self.print(line)
        answer = await asyncio.get_running_loop().run_in_executor(None, self.input_fn, "Start? [y/N] ")
        return answer.strip().lower() in ("y", "yes")


async def chat(provider: Provider, workspace: Workspace, ui: TerminalUI | None = None,
               first_message: str | None = None) -> None:
    ui = ui or TerminalUI()
    loop = asyncio.get_running_loop()
    async with Agent(provider, workspace, ui.confirm, ui.on_event) as agent:
        ui.print(f"Synthesizer assistant ({provider.name}: {provider.model}); workspace {workspace.root}")
        ui.print(HELP)
        pending = first_message
        while True:
            if pending is None:
                try:
                    pending = await loop.run_in_executor(None, ui.input_fn, "\nyou> ")
                except (EOFError, KeyboardInterrupt):
                    break
            text, pending = pending.strip(), None
            if not text:
                continue
            if text in ("/quit", "/exit", "/q"):
                break
            if text == "/help":
                ui.print(HELP)
                continue
            if text == "/usage":
                ui.print(f"  tokens: {json.dumps(agent.usage)}")
                continue
            if text == "/save":
                path = agent.image_dir / "transcript.json"
                save_transcript(path, agent.messages)
                ui.print(f"  saved {path}")
                continue
            await agent.send(text)
        save_transcript(agent.image_dir / "transcript.json", agent.messages) if agent.messages else None
