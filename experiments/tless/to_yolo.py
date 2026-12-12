"""COCO sets -> Ultralytics YOLO-seg layout, plus one image-list file per training arm.

Every image gets a symlink under <out>/<set>/images and a polygon label under
<out>/<set>/labels (Ultralytics finds labels by swapping /images/ for /labels/).
Arms mix sets by listing image paths; a set listed with repeat k appears k times.

Usage: python to_yolo.py --sets ~/exp_tless/sets --out ~/exp_tless/yolo
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

# arm name -> [(set name, repeat)]; real repeated so it is ~20% of the mixed samples
ARMS = {
    "real200": [("real_200", 1)],
    "realall": [("real_pool", 1)],
    "ours": [("ours_10k", 1)],
    "ours+real200": [("ours_10k", 1), ("real_200", 12)],
    "ourstex": [("ourstex_10k", 1)],
    "ourstex+real200": [("ourstex_10k", 1), ("real_200", 12)],
    "tuned": [("tuned_10k", 1)],
    "tuned+real200": [("tuned_10k", 1), ("real_200", 12)],
    "dense3": [("dense3_10k", 1)],
    "dense3+real200": [("dense3_10k", 1), ("real_200", 12)],
    # data-needs curve: fewer synthetic images, fewer real images (real_50 is a subset of real_200)
    "dense3_1k": [("dense3_1k", 1)],
    "dense3_3k": [("dense3_3k", 1)],
    "real50": [("real_50", 1)],
    "dense3+real50": [("dense3_10k", 1), ("real_50", 48)],
    "pbr": [("pbr_10k", 1)],
    "pbr+real200": [("pbr_10k", 1), ("real_200", 12)],
}


def polygon(rle):
    m = mask_utils.decode(rle)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    return c if len(c) >= 3 else None


def convert(coco_path: Path, out: Path):
    coco = json.loads(coco_path.read_text())
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    paths = []
    for im in coco["images"]:
        src = Path(im["file_name"])
        stem = "_".join(src.parts[-3:]).replace(os.sep, "_").rsplit(".", 1)[0]
        dst = out / "images" / (stem + src.suffix)
        if not dst.exists():
            dst.symlink_to(src)
        w, h = im["width"], im["height"]
        lines = []
        for a in by_img.get(im["id"], []):
            p = polygon(a["segmentation"])
            if p is None:
                continue
            xy = (p / [w, h]).clip(0, 1).reshape(-1)
            lines.append(" ".join([str(a["category_id"] - 1), *(f"{v:.5f}" for v in xy)]))
        (out / "labels" / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        paths.append(str(dst))
    print(f"{coco_path.stem}: {len(paths)} images")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.sets, a.out = a.sets.resolve(), a.out.resolve()
    names ={s for arm in ARMS.values() for s, _ in arm} | {"real_test"}
    lists = {n: convert(a.sets / f"{n}.json", a.out / n) for n in sorted(names) if (a.sets / f"{n}.json").exists()}
    names_yaml = "\n".join(f"  {i}: obj_{i + 1:02d}" for i in range(30))
    for arm, parts in ARMS.items():
        if not all(s in lists for s, _ in parts):
            print(f"skip arm {arm}: missing set")
            continue
        imgs = [p for s, k in parts for _ in range(k) for p in lists[s]]
        (a.out / f"{arm}.txt").write_text("\n".join(imgs) + "\n")
        (a.out / f"{arm}.yaml").write_text(
            f"path: {a.out}\ntrain: {a.out / (arm + '.txt')}\nval: {a.out / 'real_test' / 'images'}\nnames:\n{names_yaml}\n")
        print(f"arm {arm}: {len(imgs)} samples")


if __name__ == "__main__":
    main()
