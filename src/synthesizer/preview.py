"""Fast, low-quality previews of a spec and quick looks at single assets."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import trimesh

from .assets import _scene_mesh
from .estimate import Recorder, asset_seconds, estimate, timing_from_run
from .pipeline import clear_renders, generate
from .spec import DatasetSpec
from .visualize import load_coco, overlay

PREVIEW_MAX_WIDTH = 480
PREVIEW_SAMPLES = 16


def preview_spec(spec: DatasetSpec, out_dir: Path, frames: int) -> DatasetSpec:
    """Same scene content, fewer frames, smaller and noisier images."""
    s = spec.model_copy(deep=True)
    s.num_frames = frames
    s.output_dir = out_dir
    s.render.samples = min(s.render.samples, PREVIEW_SAMPLES)
    for cam in s.cameras:
        w, h = s.camera_resolution(cam)
        f = min(1.0, PREVIEW_MAX_WIDTH / w)
        cam.resolution = (max(1, round(w * f)), max(1, round(h * f)))
        if cam.intrinsics is not None:
            k = cam.intrinsics
            k.fx, k.fy, k.cx, k.cy = k.fx * f, k.fy * f, k.cx * f, k.cy * f
    return s


def render_preview(
    spec: DatasetSpec, out_dir: Path, frames: int = 2, on_event: Callable[[dict], None] = lambda e: None
) -> tuple[list, dict]:
    """Render a preview; returns ([(file_name, overlay image)], stats).

    ``stats`` also holds the preview's ``timing`` and a rough ``estimate`` for
    the full spec, scaled from the preview's settings."""
    small = preview_spec(spec, out_dir, frames)
    clear_renders(out_dir)  # never show stale frames from an earlier version of the spec
    rec = Recorder(on_event)
    stats = generate(small, on_event=rec)
    stats["timing"] = timing_from_run(small, rec, "preview")
    stats["estimate"] = estimate(spec, stats["timing"], asset_seconds(out_dir / "_assets"))
    coco = load_coco(out_dir)
    images = [im for im in coco["images"] if im["frame"] < frames]
    return [(im["file_name"], overlay(out_dir, im, coco)) for im in images], stats


# ------------------------------------------------------------------ assets
def mesh_report(path: Path) -> dict:
    """Facts about a mesh file that help choose up_axis and unit_scale."""
    scene = trimesh.load(str(path), force="scene")
    if not scene.geometry:
        raise ValueError(f"{path}: no mesh geometry found")
    mesh = _scene_mesh(scene)
    ext = np.asarray(mesh.extents, dtype=float)
    longest = float(ext.max())
    guess = "mm" if longest > 30 else "cm" if longest > 3 else "m"
    textured = any(
        getattr(getattr(g.visual, "material", None), attr, None) is not None
        for g in scene.geometry.values()
        for attr in ("baseColorTexture", "image")
    )
    suffix = path.suffix.lower()
    return {
        "file": str(path),
        "format": suffix,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "has_texture": textured,
        "extents_in_file_units": [round(float(e), 6) for e in ext],
        "longest_side_if_units_are": {
            "m": round(longest, 6), "cm": round(longest * 0.01, 6), "mm": round(longest * 0.001, 6),
        },
        "guessed_units": guess,
        "guessed_unit_scale": {"m": 1.0, "cm": 0.01, "mm": 0.001}[guess],
        "default_up_axis": "y" if suffix in (".glb", ".gltf", ".obj") else "z",
    }


def thumbnail_spec(path: Path, up_axis: str | None, unit_scale: float, out_dir: Path, size_m: float) -> DatasetSpec:
    """One upright object on a plain table, seen from the front and from above."""
    L = max(size_m, 0.01)
    return DatasetSpec.model_validate({
        "name": "asset_inspect",
        "num_frames": 1,
        "output_dir": str(out_dir),
        "objects": [{
            "name": "asset", "category": "asset",
            "source": {"file": str(path), "up_axis": up_axis, "unit_scale": unit_scale},
        }],
        "workspace": {"type": "table", "spawn_area": [0.0, 0.0],
                      "surface": {"color_value": [0.55, 0.55], "roughness": [0.6, 0.6]}},
        "physics": {"mode": "place"},
        "cameras": [
            {"name": "front", "type": "fixed", "position": [0, -2.8 * L, 1.7 * L],
             "look_at": [0, 0, 0.25 * L], "fov_deg": 40, "position_jitter": 0, "look_at_jitter": 0,
             "roll_jitter_deg": 0, "resolution": [360, 270]},
            {"name": "top", "type": "fixed", "position": [0, 0, 3.6 * L], "look_at": [0, 0, 0],
             "fov_deg": 40, "position_jitter": 0, "look_at_jitter": 0, "roll_jitter_deg": 0,
             "resolution": [360, 270]},
        ],
        "lighting": {"count": 2, "irradiance": 2.5, "temperature_k": 5500},
        "environment": {"strength": 0.3, "color_value": 0.3},
        "render": {"samples": PREVIEW_SAMPLES, "resolution": [360, 270]},
        "output": {"min_visible_pixels": 1, "min_visible_objects": 0, "formats": ["coco"]},
    })
