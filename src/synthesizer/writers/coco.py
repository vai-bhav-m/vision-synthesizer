"""COCO detection / instance-segmentation export."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def rle_encode(mask: np.ndarray) -> dict:
    """Uncompressed COCO RLE (column-major, starts with a run of zeros)."""
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0] == 1:
        counts = [0] + counts
    return {"size": list(mask.shape), "counts": counts}


def rle_decode(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in rle["counts"]:
        flat[pos:pos + c] = val
        pos, val = pos + c, 1 - val
    return flat.reshape((h, w), order="F")


def write_coco(records: list[dict], categories: list[str], path: Path, name: str) -> None:
    images, annotations = [], []
    ann_id = 1
    for img_id, r in enumerate(records, start=1):
        images.append({
            "id": img_id, "file_name": r["file_name"], "width": r["width"], "height": r["height"],
            "frame": r["frame"], "camera": r["camera"],
        })
        for inst in r["instances"]:
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": inst["category_id"],
                "bbox": inst["bbox"], "area": inst["area"], "iscrowd": 0,
                "segmentation": inst["rle"],
            })
            ann_id += 1
    coco = {
        "info": {"description": name, "version": "1.0",
                 "date_created": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": c, "supercategory": "object"} for i, c in enumerate(categories)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coco))
