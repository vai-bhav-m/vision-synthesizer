from __future__ import annotations

import json

import pytest

from synthesizer.estimate import FIXED_SHARE, Recorder, asset_seconds, estimate, human, timing_from_run


def _spec(tmp_path, **over):
    from conftest import make_spec

    spec = make_spec(tmp_path)
    for k, v in over.items():
        setattr(spec, k, v)
    return spec


def _fake_run(spec, frames: int, sec: dict[str, float], layout_s=0.5, startup=3.0) -> Recorder:
    """Events with controlled timestamps, as the pipeline would emit them."""
    rec = Recorder()
    t = 0.0

    def emit(e):
        rec.events.append((t, e))

    emit({"type": "backend", "name": "blender", "detail": "test cpu"})
    t += 1.0
    emit({"type": "assets_ready", "count": 3})
    for f in range(frames):
        t += layout_s if spec.scene_view(f)[1] == 0 else 0.01
        emit({"type": "layout_done", "frame": f})
    emit({"type": "render_start", "frames": frames, "images": frames * len(spec.cameras)})
    t += startup
    for f in range(frames):
        for c in spec.cameras:
            t += sec[c.name]
            emit({"type": "image_done", "frame": f, "camera": c.name, "seconds": sec[c.name]})
    return rec


def test_timing_and_measured_estimate(tmp_path):
    spec = _spec(tmp_path)
    names = [c.name for c in spec.cameras]
    rec = _fake_run(spec, 2, {n: 2.0 for n in names})
    timing = timing_from_run(spec, rec, "benchmark")
    assert timing["scene_layout_s"] == pytest.approx(0.5)
    assert timing["startup_s"] == pytest.approx(3.0)
    assert timing["frame_overhead_s"] == pytest.approx(0.0)
    spec.num_frames = 100
    est = estimate(spec, timing, assets_s=10)
    expected = 10 + 100 * 0.5 + 3 + 100 * 2.0 * len(names)
    assert est["seconds"] == pytest.approx(expected, abs=1)
    assert est["images"] == 100 * len(names)
    assert "measured" in est["basis"]
    assert est["range_s"][0] < est["seconds"] < est["range_s"][1]


def test_preview_timing_scales_with_pixels_and_samples(tmp_path):
    spec = _spec(tmp_path)
    small = spec.model_copy(deep=True)
    small.render.samples = spec.render.samples // 4
    names = [c.name for c in spec.cameras]
    timing = timing_from_run(small, _fake_run(small, 2, {n: 1.0 for n in names}, startup=0), "preview")
    spec.num_frames = 10
    est = estimate(spec, timing)
    # 4x the work: fixed share stays, the rest scales
    per_image = 1.0 * (FIXED_SHARE + (1 - FIXED_SHARE) * 4)
    assert est["per_image_s"] == pytest.approx(per_image, rel=0.01)
    assert "rough" in est["basis"]


def test_views_make_physics_cheaper(tmp_path):
    spec = _spec(tmp_path)
    names = [c.name for c in spec.cameras]
    timing = timing_from_run(spec, _fake_run(spec, 2, {n: 1.0 for n in names}, layout_s=2.0), "benchmark")
    spec.num_frames = 100
    one = estimate(spec, timing)
    spec.randomization.views_per_scene = 10
    ten = estimate(spec, timing)
    assert ten["scenes"] == 10 and one["scenes"] == 100
    assert ten["breakdown_s"]["layout_physics"] < one["breakdown_s"]["layout_physics"] / 5


def test_asset_seconds_and_human(tmp_path):
    (tmp_path / "a.parts.json").write_text(json.dumps({"seconds": 4.5, "parts": []}))
    (tmp_path / "b.parts.json").write_text(json.dumps({"seconds": 1.5, "parts": []}))
    (tmp_path / "a.json").write_text("{}")
    assert asset_seconds(tmp_path) == pytest.approx(6.0)
    assert human(42) == "42 s"
    assert human(600) == "10 min"
    assert human(3 * 3600 + 600) == "3 h 10 min"
    assert "days" in human(5 * 86400)
