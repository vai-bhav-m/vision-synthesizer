"""Label overlays: draw masks, boxes and class names on rendered images."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .writers.coco import rle_decode

PALETTE = np.array(
    [[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
     [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212]],
    dtype=float,
)


def load_coco(root: Path) -> dict:
    coco = json.loads((root / "annotations" / "coco.json").read_text())
    by_image: dict[int, list] = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    coco["_by_image"] = by_image
    coco["_names"] = {c["id"]: c["name"] for c in coco["categories"]}
    return coco


def overlay(root: Path, image: dict, coco: dict, caption: bool = True) -> Image.Image:
    """RGB image and the same image with labels, side by side. `caption` adds the file name and label count."""
    rgb = np.array(Image.open(root / "images" / image["file_name"]).convert("RGB"))
    out = rgb.astype(float)
    anns = coco["_by_image"].get(image["id"], [])
    for k, a in enumerate(anns):
        m = rle_decode(a["segmentation"]).astype(bool)
        out[m] = out[m] * 0.45 + PALETTE[k % len(PALETTE)] * 0.55
    labelled = Image.fromarray(out.astype(np.uint8))
    draw = ImageDraw.Draw(labelled)
    for k, a in enumerate(anns):
        x, y, w, h = a["bbox"]
        colour = tuple(int(c) for c in PALETTE[k % len(PALETTE)])
        draw.rectangle([x, y, x + w, y + h], outline=colour, width=2)
        draw.text((x + 3, y + 2), coco["_names"][a["category_id"]], fill=(255, 255, 255))
    if caption:
        draw.text((5, 5), f"{image['file_name']}  ({len(anns)} labelled)", fill=(255, 255, 255))
    return Image.fromarray(np.concatenate([rgb, np.array(labelled)], axis=1))


def to_png(img: Image.Image, max_width: int = 1024) -> bytes:
    if img.width > max_width:
        img = img.resize((max_width, round(img.height * max_width / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
