"""How long will a generation take? Measured, then extrapolated.

Timings come from a real run of the same spec on this machine: either the
preview (smaller, noisier images, so the result is *scaled* and rough) or a
benchmark that renders one frame at full quality (so the result is
*measured*). The estimate splits the work the way the pipeline does:

- asset preparation, once (convex decomposition dominates; read from the
  asset cache so a warm cache still counts the cold cost);
- one physics layout per scene, and a cheaper layout per extra view;
- renderer start-up, once;
- per image, per camera, scaled by pixels x samples when the timing came from
  other render settings. Part of an image's time (scene sync, ID pass,
  writing files) does not scale with samples; ``FIXED_SHARE`` models that.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

from .spec import DatasetSpec

FIXED_SHARE = 0.05  # share of an image time that does not grow with pixels x samples (calibrated on CPU Cycles)
DEFAULT_VIEW_LAYOUT_S = 0.02


class Recorder:
    """Wraps an event handler and keeps (seconds since start, event) pairs."""

    def __init__(self, forward: Callable[[dict], None] = lambda e: None):
        self.t0 = time.monotonic()
        self.events: list[tuple[float, dict]] = []
        self.forward = forward

    def __call__(self, event: dict) -> None:
        self.events.append((time.monotonic() - self.t0, event))
        self.forward(event)


def _work(spec: DatasetSpec, cam) -> float:
    w, h = spec.camera_resolution(cam)
    return float(w * h * spec.render.samples)


def timing_from_run(spec_run: DatasetSpec, rec: Recorder, kind: str) -> dict:
    """Summarise a finished run (preview or benchmark) of ``spec_run``."""
    ev = rec.events
    t_assets = next((t for t, e in ev if e["type"] == "assets_ready"), None)
    t_render = next((t for t, e in ev if e["type"] == "render_start"), None)
    done = [(t, e) for t, e in ev if e["type"] == "image_done"]

    scene_s, view_s, prev = [], [], t_assets
    for t, e in ev:
        if e["type"] == "layout_done" and prev is not None:
            (view_s if spec_run.scene_view(e["frame"])[1] else scene_s).append(t - prev)
            prev = t

    cams: dict[str, dict] = {}
    for c in spec_run.cameras:
        secs = [e["seconds"] for _, e in done if e["camera"] == c.name]
        if secs:
            cams[c.name] = {"seconds": sum(secs) / len(secs), "work": _work(spec_run, c)}
    startup = overhead = 0.0
    if done and t_render is not None:
        startup = max(0.0, done[0][0] - t_render - done[0][1]["seconds"])
        frames = len({e["frame"] for _, e in done})
        wall = done[-1][0] - done[0][0] + done[0][1]["seconds"]
        overhead = max(0.0, (wall - sum(e["seconds"] for _, e in done)) / frames)
    backend = next((e for _, e in ev if e["type"] == "backend"), {})
    return {
        "kind": kind,  # preview | benchmark
        "cameras": cams,
        "scene_layout_s": sum(scene_s) / len(scene_s) if scene_s else None,
        "view_layout_s": sum(view_s) / len(view_s) if view_s else None,
        "startup_s": startup,
        "frame_overhead_s": overhead,
        "device": backend.get("detail"),
        "measured_at": time.time(),
    }


def asset_seconds(cache: Path) -> float:
    """Cold-cache cost of the expensive asset work recorded in the cache."""
    total = 0.0
    for f in cache.glob("*.parts.json"):
        try:
            total += float(json.loads(f.read_text()).get("seconds", 0))
        except (ValueError, OSError):
            pass
    return total


def human(seconds: float) -> str:
    s = int(round(seconds))
    if s < 90:
        return f"{s} s"
    m = round(s / 60)
    if m < 90:
        return f"{m} min"
    h, m = divmod(m, 60)
    if h < 48:
        return f"{h} h {m} min" if m else f"{h} h"
    return f"{h / 24:.1f} days"


def estimate(spec: DatasetSpec, timing: dict, assets_s: float = 0.0, num_frames: int | None = None) -> dict:
    """Extrapolate a timing to a whole run of ``spec``."""
    n = num_frames or spec.num_frames
    scenes = math.ceil(n / spec.randomization.views_per_scene)
    scene_s = timing.get("scene_layout_s") or 0.0
    view_s = timing.get("view_layout_s")
    view_s = DEFAULT_VIEW_LAYOUT_S if view_s is None else view_s
    layout = scenes * scene_s + (n - scenes) * view_s

    per_frame, scaled = 0.0, False
    for c in spec.cameras:
        m = timing["cameras"].get(c.name)
        if m is None:  # camera added after the measurement: borrow the slowest one
            m = max(timing["cameras"].values(), key=lambda v: v["seconds"])
            scaled = True
        ratio = _work(spec, c) / m["work"]
        if abs(ratio - 1) > 1e-6:
            scaled = True
        per_frame += m["seconds"] * (FIXED_SHARE + (1 - FIXED_SHARE) * ratio)
    render = timing.get("startup_s", 0.0) + n * (per_frame + timing.get("frame_overhead_s", 0.0))
    total = assets_s + layout + render
    rough = scaled or timing["kind"] != "benchmark"
    # rough: render-time scaling across settings is +-50% or so
    lo, hi = (0.6, 1.6) if rough else (0.8, 1.3)  # measured: label writing (BOP masks) is not timed
    return {
        "frames": n,
        "images": n * len(spec.cameras),
        "scenes": scenes,
        "seconds": round(total),
        "range_s": [round(total * lo), round(total * hi)],
        "human": f"about {human(total)} ({human(total * lo)} to {human(total * hi)})",
        "breakdown_s": {"assets": round(assets_s, 1), "layout_physics": round(layout, 1),
                        "render": round(render, 1)},
        "per_image_s": round(per_frame / len(spec.cameras), 2),
        "basis": ("scaled from the preview (smaller, fewer samples): rough"
                  if rough else "measured from a full-quality benchmark frame"),
        "device": timing.get("device"),
    }


def benchmark(spec: DatasetSpec, out_dir: Path, on_event: Callable[[dict], None] = lambda e: None) -> tuple[dict, dict]:
    """Render one frame at full quality into ``out_dir``; return (timing, estimate)."""
    from .pipeline import clear_renders, generate

    out_dir = Path(out_dir)
    clear_renders(out_dir)  # re-render so the frame is actually timed
    s = spec.model_copy(deep=True)
    s.num_frames = 1
    s.output_dir = out_dir
    rec = Recorder(on_event)
    generate(s, on_event=rec)
    timing = timing_from_run(s, rec, "benchmark")
    return timing, estimate(spec, timing, asset_seconds(out_dir / "_assets"))
