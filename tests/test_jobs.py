"""Background job handling, with a tiny Python script standing in for ``synth generate``."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from synthesizer.jobs import JobError, JobManager

EVENTS_OK = r'''
import json, time
def ev(**e): print(json.dumps(e), flush=True)
ev(type="render_start", images=2, frames=2)
ev(type="image_done", frame=0, camera="top", done=1, total=2, seconds=0.1)
ev(type="image_done", frame=1, camera="top", done=2, total=2, seconds=0.3)
ev(type="finished", images=2, annotations=5, per_category={"box": 5}, empty_images=0)
'''

# Starts a grandchild (sleeping), writes its pid, reports progress, then sleeps.
EVENTS_SLOW = r'''
import json, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open("child.pid", "w").write(str(child.pid))
def ev(**e): print(json.dumps(e), flush=True)
ev(type="render_start", images=4, frames=4)
ev(type="image_done", frame=0, camera="top", done=1, total=4, seconds=2.0)
time.sleep(60)
'''


def spec_file(tmp_path: Path) -> Path:
    p = tmp_path / "demo.yaml"
    p.write_text("name: demo\n")
    return p


def wait_state(jm: JobManager, job_id: str, states=("finished", "failed", "cancelled"), timeout=15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = jm.status(job_id)
        if st["state"] in states:
            return st
        time.sleep(0.05)
    raise AssertionError(f"job did not reach {states}: {jm.status(job_id)}")


def gone(pid: int, timeout=5.0) -> bool:
    """True once ``pid`` no longer exists (or is only a zombie awaiting reaping)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            if Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] == "Z":
                return True
        except OSError:
            return True
        time.sleep(0.05)
    return False


def test_finished_job(tmp_path, fake_job):
    fake_job.script = EVENTS_OK
    jm = JobManager(tmp_path / "jobs")
    st = jm.start(spec_file(tmp_path), "demo", tmp_path / "datasets" / "demo", num_frames=2)
    assert st["state"] in ("running", "finished")
    assert st["dataset"] == str(tmp_path / "datasets" / "demo")
    cmd = fake_job.calls[0]
    assert cmd[cmd.index("generate") + 1] == str(tmp_path / "demo.yaml")
    assert "--events-json" in cmd and cmd[cmd.index("--frames") + 1] == "2"

    st = wait_state(jm, st["id"])
    assert st["state"] == "finished"
    assert st["images_done"] == 2 and st["images_total"] == 2
    assert st["result"] == {"images": 2, "annotations": 5, "per_category": {"box": 5}, "empty_images": 0}
    assert "error" not in st and "eta_s" not in st
    assert [j["id"] for j in jm.list()] == [st["id"]]


def test_failed_job_surfaces_output(tmp_path, fake_job):
    fake_job.script = "import sys; print('Traceback: something broke'); sys.exit(3)"
    jm = JobManager(tmp_path / "jobs")
    st = wait_state(jm, jm.start(spec_file(tmp_path), "demo", tmp_path / "out")["id"])
    assert st["state"] == "failed"
    assert "something broke" in st["error"]


def test_failed_job_uses_error_event(tmp_path, fake_job):
    fake_job.script = (
        "import json, sys; print('noise'); "
        "print(json.dumps({'type': 'error', 'message': 'blender not found'})); sys.exit(1)"
    )
    jm = JobManager(tmp_path / "jobs")
    st = wait_state(jm, jm.start(spec_file(tmp_path), "demo", tmp_path / "out")["id"])
    assert st["state"] == "failed"
    assert st["error"] == "blender not found"


def test_exit_zero_without_finished_event_is_failed(tmp_path, fake_job):
    fake_job.script = "pass"
    jm = JobManager(tmp_path / "jobs")
    st = wait_state(jm, jm.start(spec_file(tmp_path), "demo", tmp_path / "out")["id"])
    assert st["state"] == "failed" and st["error"]


def test_running_progress_limit_and_cancel(tmp_path, fake_job):
    fake_job.script = EVENTS_SLOW
    jm = JobManager(tmp_path / "jobs")
    job = jm.start(spec_file(tmp_path), "demo", tmp_path / "out")
    pid_file = tmp_path / "child.pid"  # job cwd is the spec's folder
    deadline = time.time() + 10
    while time.time() < deadline and not (pid_file.is_file() and jm.status(job["id"])["images_done"]):
        time.sleep(0.05)
    child = int(pid_file.read_text())

    st = jm.status(job["id"])
    assert st["state"] == "running"
    assert st["images_done"] == 1 and st["images_total"] == 4
    assert st["eta_s"] == 6

    with pytest.raises(JobError, match="still running"):
        jm.start(spec_file(tmp_path), "other", tmp_path / "out2")

    st = jm.cancel(job["id"])
    assert st["state"] == "cancelled"
    assert gone(jm._load(job["id"])["pid"]), "job process still alive after cancel"
    assert gone(child), "grandchild (e.g. Blender) still alive after cancel: process group not killed"
    # cancelling again is a no-op
    assert jm.cancel(job["id"])["state"] == "cancelled"

    # a new job may start now
    fake_job.script = EVENTS_OK
    time.sleep(1.0)  # job ids have one-second resolution
    st2 = wait_state(jm, jm.start(spec_file(tmp_path), "demo", tmp_path / "out")["id"])
    assert st2["state"] == "finished"


def test_unknown_job(tmp_path):
    jm = JobManager(tmp_path / "jobs")
    for bad in ("nope", "../jobs/x", "a/b"):
        with pytest.raises(JobError, match="no job"):
            jm.status(bad)
        with pytest.raises(JobError):
            jm.cancel(bad)
    assert jm.list() == []


def test_status_after_restart_finished(tmp_path, fake_job):
    fake_job.script = EVENTS_OK
    jm = JobManager(tmp_path / "jobs")
    job_id = wait_state(jm, jm.start(spec_file(tmp_path), "demo", tmp_path / "out")["id"])["id"]
    jm2 = JobManager(tmp_path / "jobs")  # e.g. the MCP server restarted
    assert jm2._procs == {}
    st = jm2.status(job_id)
    assert st["state"] == "finished" and st["images_done"] == 2


def test_status_and_cancel_after_restart_running(tmp_path, fake_job):
    fake_job.script = "import time; time.sleep(60)"
    jm = JobManager(tmp_path / "jobs")
    job = jm.start(spec_file(tmp_path), "demo", tmp_path / "out")
    proc: subprocess.Popen = jm._procs[job["id"]]

    jm2 = JobManager(tmp_path / "jobs")
    assert jm2.status(job["id"])["state"] == "running"
    with pytest.raises(JobError, match="still running"):
        jm2.start(spec_file(tmp_path), "demo", tmp_path / "out")
    # In a real restart the old server is gone and init reaps the job; here the
    # test process is still its parent, so reap it in the background (as init would).
    reaper = threading.Thread(target=proc.wait, daemon=True)
    reaper.start()
    t0 = time.time()
    st = jm2.cancel(job["id"])
    assert st["state"] == "cancelled"
    assert time.time() - t0 < 5, "cancel of a non-child job waited for the SIGKILL fallback"
    reaper.join(timeout=5)
    assert proc.returncode is not None
