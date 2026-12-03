"""Blender backend (host side): finds Blender and runs the worker in it.

Blender is used either as the ``blender`` program (any install, run headless)
or as the ``bpy`` Python module from PyPI. Either way the worker runs in a
separate process, so a crash in Blender never takes down the caller.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

from ..base import Backend, BackendError, BackendStatus, EventHandler, RenderJob

WORKER = Path(__file__).with_name("worker.py")
EVENT_PREFIX = "SYNTH_EVENT "


class BlenderBackend(Backend):
    name = "blender"
    description = "Blender Cycles path tracer (CPU, or NVIDIA/AMD/Intel/Apple GPUs)."

    def __init__(self, executable: str | None = None, verbose: bool = False):
        self.executable = executable or os.environ.get("SYNTH_BLENDER")
        self.verbose = verbose

    # ------------------------------------------------------------- discovery
    def _command(self) -> list[str]:
        exe = self.executable
        if exe:
            path = shutil.which(exe) or (exe if Path(exe).is_file() else None)
            if not path:
                raise BackendError(f"Blender executable not found: {exe}")
        else:
            path = shutil.which("blender")
        if path:
            return [path, "--background", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(WORKER), "--"]
        if importlib.util.find_spec("bpy") is not None:
            return [sys.executable, str(WORKER), "--"]
        raise BackendError(
            "Blender not found. Install Blender (blender.org) and put `blender` on PATH, "
            "set SYNTH_BLENDER=/path/to/blender, or `pip install bpy` "
            "(needs the Python version that bpy release supports)."
        )

    def status(self) -> BackendStatus:
        try:
            cmd = self._command()
        except BackendError as e:
            return BackendStatus(False, str(e))
        how = "bpy module in " + cmd[0] if cmd[0] == sys.executable else cmd[0]
        return BackendStatus(True, how)

    # ------------------------------------------------------------- execution
    def _run(self, job: dict, workdir: Path, on_event: EventHandler) -> list[dict]:
        workdir.mkdir(parents=True, exist_ok=True)
        job_path = workdir / "_blender_job.json"
        job_path.write_text(json.dumps(job, default=str))
        cmd = self._command() + [str(job_path)]
        events: list[dict] = []
        tail: deque[str] = deque(maxlen=40)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            pos = line.find(EVENT_PREFIX)
            if pos >= 0:
                event = json.loads(line[pos + len(EVENT_PREFIX):])
                events.append(event)
                on_event(event)
                continue
            tail.append(line)
            if self.verbose:
                print(line, end="", file=sys.stderr)
        code = proc.wait()
        if code != 0:
            raise BackendError(f"Blender exited with code {code}. Last output:\n{''.join(tail)}")
        return events

    def devices(self) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            events = self._run({"mode": "devices"}, Path(tmp), lambda e: None)
        found = [e for e in events if e.get("type") == "devices"]
        return found[0] if found else {}

    def render(self, job: RenderJob, on_event: EventHandler) -> None:
        payload = {
            "mode": "render",
            "assets": {k: str(v) for k, v in job.assets.items()},
            "render": job.render,
            "frames": [
                {"index": f.index, "layout": str(f.layout),
                 "outputs": {cam: {k: str(p) for k, p in o.items()} for cam, o in f.outputs.items()}}
                for f in job.frames
            ],
            "workdir": str(job.workdir),
        }
        self._run(payload, job.workdir, on_event)


__all__ = ["BlenderBackend"]
