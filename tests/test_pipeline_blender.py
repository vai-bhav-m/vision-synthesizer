"""End-to-end render with Blender (slow). Run with ``-m blender`` or deselect with ``-m 'not blender'``."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from synthesizer.spec import DatasetSpec


def _have_bpy() -> bool:
    try:
        import bpy  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.blender
@pytest.mark.skipif(not _have_bpy(), reason="bpy not importable")
def test_generate_tiny(tmp_path):
    from synthesizer.pipeline import generate
    from synthesizer.writers.coco import rle_decode

    spec = DatasetSpec.model_validate({
        "name": "tiny",
        "seed": 3,
        "num_frames": 1,
        "output_dir": str(tmp_path / "ds"),
        "objects": [
            {"name": "cube", "category": "box", "source": {"primitive": "box"}, "count": 1, "size": 0.1},
            {"name": "ball", "category": "sphere", "source": {"primitive": "sphere"}, "count": 1, "size": 0.1},
        ],
        "cameras": [{"type": "fixed", "name": "top", "position": [0, -0.3, 0.6],
                     "position_jitter": 0, "look_at_jitter": 0, "roll_jitter_deg": 0}],
        "physics": {"settle_time_s": 1.0},
        "render": {"resolution": [96, 72], "samples": 4, "denoise": False, "device": "cpu"},
        "output": {"min_visible_objects": 2, "min_visible_pixels": 10},
    })
    stats = generate(spec)
    root = tmp_path / "ds"
    stem = "000000_top"
    assert (root / "images" / f"{stem}.png").is_file()
    assert (root / "masks/instance" / f"{stem}.png").is_file()
    assert (root / "masks/semantic" / f"{stem}.png").is_file()
    assert (root / "depth" / f"{stem}.png").is_file()
    assert (root / "annotations" / "coco.json").is_file()
    assert not (root / "_raw" / f"{stem}.npz").exists()
    assert Image.open(root / "images" / f"{stem}.png").size == (96, 72)
    assert stats["images"] == 1 and stats["annotations"] >= 1

    coco = json.loads((root / "annotations" / "coco.json").read_text())
    (rec,) = [json.loads(l) for l in (root / "annotations" / "frames.jsonl").read_text().splitlines()]
    K = np.array(rec["K"])
    inst = np.array(Image.open(root / "masks/instance" / f"{stem}.png"))
    by_id = {o["instance_id"]: o for o in rec["objects"]}
    assert len(coco["annotations"]) == len(by_id)
    for o in rec["objects"]:
        centre = np.array(o["obj2cam"])[:3, 3]
        assert centre[2] > 0
        uv = (K @ centre)[:2] / centre[2]
        mask = inst == o["instance_id"]
        assert mask.sum() == o["area"]
        ys, xs = np.nonzero(mask)
        centroid = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
        assert np.linalg.norm(centroid - uv) < 10, (o["category"], centroid, uv)
    for a in coco["annotations"]:
        assert rle_decode(a["segmentation"]).sum() == a["area"]
