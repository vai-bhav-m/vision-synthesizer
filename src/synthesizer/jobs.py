"""Background generation jobs.

Each job is a separate ``synth generate`` process started in its own session,
so it keeps running if the AI client disconnects and can be cancelled as a
group (the Blender process included). State lives on disk in
``<workspace>/jobs/<id>.json`` and ``<id>.log``, so a restarted server can
still report on jobs it started earlier.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


class JobError(RuntimeError):
    pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class JobManager:
    def __init__(self, jobs_dir: Path):
        self.dir = jobs_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._procs: dict[str, subprocess.Popen] = {}

    # ------------------------------------------------------------- lifecycle
    def start(self, spec_path: Path, name: str, output_dir: Path, num_frames: int | None = None) -> dict:
        running = [j for j in self.list() if j["state"] == "running"]
        if running:
            raise JobError(
                f"job {running[0]['id']} is still running; cancel it or wait for it to finish "
                "(one generation at a time keeps the CPU/GPU from being oversubscribed)"
            )
        base = time.strftime("%Y%m%d-%H%M%S") + f"-{name}"
        job_id, n = base, 1
        while (self.dir / f"{job_id}.json").exists():  # same spec started twice in one second
            n += 1
            job_id = f"{base}-{n}"
        cmd = [sys.executable, "-m", "synthesizer.cli", "generate", str(spec_path), "--events-json"]
        if num_frames:
            cmd += ["--frames", str(num_frames)]
        log = open(self.dir / f"{job_id}.log", "w")
        kwargs: dict = {"stdout": log, "stderr": subprocess.STDOUT, "cwd": spec_path.parent}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kwargs)
        log.close()
        self._procs[job_id] = proc
        record = {
            "id": job_id, "spec": str(spec_path), "dataset": str(output_dir), "pid": proc.pid,
            "started": time.time(), "num_frames": num_frames, "cancelled": False,
        }
        self._save(record)
        return self.status(job_id)

    def cancel(self, job_id: str) -> dict:
        record = self._load(job_id)
        if self.status(job_id)["state"] != "running":
            return self.status(job_id)
        pid = record["pid"]
        try:
            if os.name == "nt":
                os.kill(pid, signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
            else:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        record["cancelled"] = True
        self._save(record)
        proc = self._procs.get(job_id)
        deadline = time.time() + 10
        while time.time() < deadline:
            if (proc.poll() is not None) if proc is not None else not _alive(pid):
                break
            time.sleep(0.2)
        else:
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        return self.status(job_id)

    # ---------------------------------------------------------------- status
    def _running(self, record: dict) -> bool:
        proc = self._procs.get(record["id"])
        if proc is not None:
            return proc.poll() is None
        return _alive(record["pid"])

    def status(self, job_id: str) -> dict:
        record = self._load(job_id)
        events, other = [], []
        log = self.dir / f"{job_id}.log"
        for line in log.read_text(errors="replace").splitlines() if log.is_file() else []:
            if line.startswith("{"):
                try:
                    events.append(json.loads(line))
                    continue
                except json.JSONDecodeError:
                    pass
            other.append(line)
        done_images = [e for e in events if e.get("type") == "image_done"]
        finished = next((e for e in events if e.get("type") == "finished"), None)
        error = next((e for e in events if e.get("type") == "error"), None)
        running = self._running(record)
        if running:
            state = "running"
        elif record.get("cancelled"):
            state = "cancelled"
        elif finished:
            state = "finished"
        else:
            state = "failed"
        elapsed = time.time() - record["started"]
        out = {
            "id": job_id, "state": state, "dataset": record["dataset"],
            "elapsed_s": round(elapsed), "images_done": 0, "images_total": None,
        }
        render_start = next((e for e in events if e.get("type") == "render_start"), None)
        if render_start:
            out["images_total"] = render_start["images"]
        if done_images:
            last = done_images[-1]
            out["images_done"] = last.get("done", len(done_images))
            out["images_total"] = last.get("total", out["images_total"])
            per = sum(e.get("seconds", 0) for e in done_images) / len(done_images)
            if running and out["images_total"]:
                out["eta_s"] = round(per * (out["images_total"] - out["images_done"]))
        if finished:
            out["result"] = {k: v for k, v in finished.items() if k != "type"}
        if state == "failed":
            out["error"] = (error or {}).get("message") or "\n".join(other[-15:]) or "process exited"
        return out

    def list(self) -> list[dict]:
        ids = sorted((p.stem for p in self.dir.glob("*.json")), reverse=True)
        return [self.status(i) for i in ids]

    # --------------------------------------------------------------- storage
    def _save(self, record: dict) -> None:
        (self.dir / f"{record['id']}.json").write_text(json.dumps(record))

    def _load(self, job_id: str) -> dict:
        path = self.dir / f"{job_id}.json"
        if "/" in job_id or not path.is_file():
            raise JobError(f"no job {job_id!r}")
        return json.loads(path.read_text())
