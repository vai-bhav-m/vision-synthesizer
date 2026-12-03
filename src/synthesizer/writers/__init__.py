"""Turn backend outputs (RGB + raw ids/depth) into dataset files.

Layout of a finished dataset::

    images/000012_overhead.png        RGB
    masks/instance/000012_overhead.png  uint16, pixel = instance id (0 = none)
    masks/semantic/000012_overhead.png  uint8, pixel = category id (0 = background)
    depth/000012_overhead.png         uint16, millimetres along the camera axis (0 = none)
    annotations/coco.json             COCO boxes + RLE instance masks
    annotations/frames.jsonl          per image: intrinsics, camera pose, object poses
    labels/000012_overhead.txt + data.yaml   YOLO
    bop/                              BOP 6D-pose format (models + train_pbr chunks), see bop.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..spec import DatasetSpec
from .coco import rle_encode, write_coco
from .yolo import write_yolo


def image_stem(frame: int, camera: str) -> str:
    return f"{frame:06d}_{camera}"


def convert_raw(raw: Path, root: Path, stem: str, id_to_cat: dict[int, int]) -> np.ndarray:
    """Write instance/semantic/depth PNGs from a backend .npz; return the ids."""
    data = np.load(raw)
    ids, depth = data["ids"], data["depth"]
    known = np.isin(ids, list(id_to_cat) or [0])
    ids = np.where(known, ids, 0).astype(np.uint16)  # drop ids not in the layout
    lut = np.zeros(int(ids.max()) + 1, dtype=np.uint16)
    for i, c in id_to_cat.items():
        if i < lut.size:
            lut[i] = c
    semantic = lut[ids]
    sem_dtype = np.uint8 if semantic.max() < 256 else np.uint16
    for sub, arr in (
        ("masks/instance", ids),
        ("masks/semantic", semantic.astype(sem_dtype)),
        ("depth", np.clip(np.rint(depth * 1000.0), 0, 65535).astype(np.uint16)),
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(root / sub / f"{stem}.png")
    raw.unlink()
    return ids


def _instances(ids: np.ndarray, layout: dict, cam: dict, cat_ids: dict[str, int], min_px: int) -> list[dict]:
    w2c = np.linalg.inv(np.array(cam["cam2world"]))
    out = []
    for o in layout["objects"]:
        iid = o["instance_id"]
        if not iid:
            continue
        mask = ids == iid
        area = int(mask.sum())
        if area < min_px:
            continue
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
        obj2cam = w2c @ np.array(o["pose"])
        out.append({
            "instance_id": iid,
            "category": o["category"],
            "category_id": cat_ids[o["category"]],
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "area": area,
            "rle": rle_encode(mask),
            "asset": o["asset"],
            "scale": o["scale"],
            "obj2cam": obj2cam.round(8).tolist(),
        })
    return out


def finalize(spec: DatasetSpec, root: Path) -> dict:
    """Convert raw outputs and (re)write every annotation file. Returns stats."""
    cats = spec.categories()
    cat_ids = {c: i + 1 for i, c in enumerate(cats)}
    min_px = spec.output.min_visible_pixels
    records = []
    for layout_path in sorted((root / "_layouts").glob("*.json")):
        layout = json.loads(layout_path.read_text())
        id_to_cat = {o["instance_id"]: cat_ids[o["category"]] for o in layout["objects"] if o["instance_id"]}
        for cam in layout["cameras"]:
            stem = image_stem(layout["index"], cam["name"])
            image = root / "images" / f"{stem}.png"
            raw = root / "_raw" / f"{stem}.npz"
            inst_png = root / "masks/instance" / f"{stem}.png"
            if not image.is_file():
                continue
            if raw.is_file():
                ids = convert_raw(raw, root, stem, id_to_cat)
            elif inst_png.is_file():
                ids = np.array(Image.open(inst_png))
            else:
                continue
            w, h = cam["resolution"]
            records.append({
                "file_name": image.name, "frame": layout["index"], "camera": cam["name"],
                "width": w, "height": h, "K": cam["K"], "cam2world": cam["cam2world"],
                "instances": _instances(ids, layout, cam, cat_ids, min_px),
            })

    if "coco" in spec.output.formats:
        write_coco(records, cats, root / "annotations" / "coco.json", spec.name)
    if "yolo" in spec.output.formats:
        write_yolo(records, cats, root)
    if "bop" in spec.output.formats:
        from .bop import write_bop  # trimesh + rasteriser: only when asked for

        write_bop(spec, root, records)
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    with open(root / "annotations" / "frames.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps({k: v for k, v in r.items() if k != "instances"} | {
                "objects": [{k: v for k, v in i.items() if k != "rle"} for i in r["instances"]]
            }) + "\n")

    per_cat = {c: 0 for c in cats}
    for r in records:
        for i in r["instances"]:
            per_cat[i["category"]] += 1
    return {
        "images": len(records),
        "annotations": sum(per_cat.values()),
        "per_category": per_cat,
        "empty_images": sum(1 for r in records if not r["instances"]),
    }
