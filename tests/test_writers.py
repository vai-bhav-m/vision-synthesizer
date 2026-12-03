from __future__ import annotations

import json

import numpy as np
import pytest
import yaml
from PIL import Image

from synthesizer.geometry import intrinsics_from_fov, look_at
from synthesizer.writers import finalize, image_stem
from synthesizer.writers.coco import rle_decode, rle_encode


# ----------------------------------------------------------------------- RLE
@pytest.mark.parametrize("seed", range(10))
def test_rle_roundtrip_random(seed):
    rng = np.random.default_rng(seed)
    h, w = rng.integers(1, 40, 2)
    mask = rng.random((h, w)) < rng.uniform(0.05, 0.95)
    rle = rle_encode(mask)
    assert rle["size"] == [h, w]
    assert sum(rle["counts"]) == h * w
    np.testing.assert_array_equal(rle_decode(rle), mask.astype(np.uint8))


def test_rle_starts_with_one():
    mask = np.zeros((4, 5), bool)
    mask[0, 0] = mask[1, 0] = True
    rle = rle_encode(mask)
    assert rle["counts"][0] == 0
    assert rle["counts"][1] == 2  # column-major: first two pixels of column 0
    np.testing.assert_array_equal(rle_decode(rle), mask)


def test_rle_full_and_empty():
    full = np.ones((3, 4), bool)
    assert rle_encode(full)["counts"] == [0, 12]
    np.testing.assert_array_equal(rle_decode(rle_encode(full)), full)
    empty = np.zeros((3, 4), bool)
    assert rle_encode(empty)["counts"] == [12]
    np.testing.assert_array_equal(rle_decode(rle_encode(empty)), empty)


def test_rle_column_major():
    mask = np.array([[0, 1], [0, 1]], bool)
    assert rle_encode(mask)["counts"] == [2, 2]


# ------------------------------------------------------------------ finalize
W, H = 40, 30


def _spec(spec_factory, **kw):
    return spec_factory(output={"min_visible_pixels": 5}, **kw)


def _build_dataset(root, spec):
    """One frame, one camera, three targets + one distractor, hand-made ids/depth."""
    for sub in ("images", "_raw", "_layouts"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    K = intrinsics_from_fov(60, W, H)
    c2w = look_at(np.array([0, 0, 1.0]), np.zeros(3))

    def obj(iid, cat, x):
        return {"instance_id": iid, "asset": "a", "category": cat, "scale": [1, 1, 1],
                "pose": np.eye(4).tolist() if x is None else [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0.05], [0, 0, 0, 1]],
                "material": {"mode": "keep"}}

    layout = {
        "index": 3,
        "objects": [obj(1, "box", 0.1), obj(2, "sphere", -0.1), obj(3, "box", 0.0),
                    obj(0, None, 0.2), obj(4, "sphere", 0.3)],
        "cameras": [{"name": "cam", "resolution": [W, H], "K": K.tolist(), "cam2world": c2w.tolist()}],
        "lights": [], "environment": {}, "surface": {},
    }
    (root / "_layouts" / "000003.json").write_text(json.dumps(layout))
    stem = image_stem(3, "cam")
    Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(root / "images" / f"{stem}.png")

    ids = np.zeros((H, W), np.uint16)
    ids[2:12, 5:15] = 1        # 10x10 box, area 100
    ids[20:25, 30:38] = 2      # 5x8 sphere, area 40
    ids[0, 0:3] = 3            # 3 px: below min_visible_pixels=5
    ids[28, 0:10] = 99         # unknown id -> dropped
    depth = np.full((H, W), 0.9876, np.float32)
    depth[0, -1] = 0.0
    depth[1, -1] = 70.0        # beyond uint16 mm -> clipped
    np.savez_compressed(root / "_raw" / f"{stem}.npz", ids=ids, depth=depth)
    return stem, layout


def test_finalize(spec_factory, tmp_path):
    spec = _spec(spec_factory)
    root = tmp_path / "ds"
    stem, layout = _build_dataset(root, spec)
    stats = finalize(spec, root)

    assert stats == {"images": 1, "annotations": 2,
                     "per_category": {"box": 1, "sphere": 1}, "empty_images": 0}
    assert not (root / "_raw" / f"{stem}.npz").exists()

    # COCO
    coco = json.loads((root / "annotations" / "coco.json").read_text())
    assert [c["name"] for c in coco["categories"]] == ["box", "sphere"]
    assert [c["id"] for c in coco["categories"]] == [1, 2]
    (img,) = coco["images"]
    assert img["file_name"] == f"{stem}.png" and (img["width"], img["height"]) == (W, H)
    anns = {a["category_id"]: a for a in coco["annotations"]}
    assert anns[1]["bbox"] == [5, 2, 10, 10] and anns[1]["area"] == 100
    assert anns[2]["bbox"] == [30, 20, 8, 5] and anns[2]["area"] == 40
    for a in coco["annotations"]:
        m = rle_decode(a["segmentation"])
        assert m.shape == (H, W) and int(m.sum()) == a["area"]
        assert a["image_id"] == img["id"] and a["iscrowd"] == 0

    # YOLO
    lines = (root / "labels" / f"{stem}.txt").read_text().splitlines()
    rows = sorted([float(v) for v in l.split()] for l in lines)
    np.testing.assert_allclose(rows[0], [0, 10 / W, 7 / H, 10 / W, 10 / H], atol=1e-6)
    np.testing.assert_allclose(rows[1], [1, 34 / W, 22.5 / H, 8 / W, 5 / H], atol=1e-6)
    data = yaml.safe_load((root / "data.yaml").read_text())
    assert data["names"] == {0: "box", 1: "sphere"}

    # Masks
    inst = np.array(Image.open(root / "masks/instance" / f"{stem}.png"))
    assert inst.dtype == np.uint16 and inst.shape == (H, W)
    assert set(np.unique(inst)) == {0, 1, 2, 3}  # 99 dropped, 3 kept in the mask
    sem = np.array(Image.open(root / "masks/semantic" / f"{stem}.png"))
    assert sem.dtype == np.uint8
    assert (sem[inst == 1] == 1).all() and (sem[inst == 2] == 2).all() and (sem[inst == 3] == 1).all()
    assert (sem[inst == 0] == 0).all()

    # Depth in mm
    d = np.array(Image.open(root / "depth" / f"{stem}.png"))
    assert d.dtype == np.uint16
    assert d[5, 5] == 988 and d[0, -1] == 0 and d[1, -1] == 65535

    # frames.jsonl
    (rec,) = [json.loads(l) for l in (root / "annotations" / "frames.jsonl").read_text().splitlines()]
    assert rec["frame"] == 3 and rec["camera"] == "cam"
    assert {o["instance_id"] for o in rec["objects"]} == {1, 2}
    o1 = next(o for o in rec["objects"] if o["instance_id"] == 1)
    np.testing.assert_allclose(
        o1["obj2cam"], np.linalg.inv(np.array(rec["cam2world"])) @ np.array(layout["objects"][0]["pose"]),
        atol=1e-7)


def test_finalize_min_visible_pixels(spec_factory, tmp_path):
    spec = spec_factory(output={"min_visible_pixels": 50})
    root = tmp_path / "ds"
    _build_dataset(root, spec)
    stats = finalize(spec, root)
    assert stats["annotations"] == 1 and stats["per_category"] == {"box": 1, "sphere": 0}


def test_finalize_is_rerunnable(spec_factory, tmp_path):
    """Second run reads the instance PNG instead of the (deleted) raw npz."""
    spec = _spec(spec_factory)
    root = tmp_path / "ds"
    _build_dataset(root, spec)
    first = finalize(spec, root)
    coco1 = json.loads((root / "annotations" / "coco.json").read_text())
    second = finalize(spec, root)
    coco2 = json.loads((root / "annotations" / "coco.json").read_text())
    assert first == second
    assert coco1["annotations"] == coco2["annotations"]


def test_finalize_formats(spec_factory, tmp_path):
    spec = spec_factory(output={"formats": ["yolo"], "min_visible_pixels": 5})
    root = tmp_path / "ds"
    _build_dataset(root, spec)
    finalize(spec, root)
    assert not (root / "annotations" / "coco.json").exists()
    assert (root / "data.yaml").exists()


def test_finalize_skips_missing_image(spec_factory, tmp_path):
    spec = _spec(spec_factory)
    root = tmp_path / "ds"
    stem, _ = _build_dataset(root, spec)
    (root / "images" / f"{stem}.png").unlink()
    assert finalize(spec, root)["images"] == 0
    assert (root / "_raw" / f"{stem}.npz").exists()
