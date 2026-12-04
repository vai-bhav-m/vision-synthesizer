"""Build the COCO training/test sets for the T-LESS synthetic-data study.

All sources end up as COCO json (RLE masks, category_id = T-LESS obj_id 1..30) that point
at the original image files, so every model reads identical labels:

  real_test        13 held-out real scenes (all images)
  real_pool        7 real-train scenes (all images, the "all real" upper bound)
  real_200         200 images sampled from real_pool (seeded)
  real_val         real_pool minus real_200: validation for generator iteration
                   (synthetic-only arms; the test scenes are never used for iteration)
  pbr_10k          10k images sampled from BOP's BlenderProc train_pbr
  ours_10k         our generator's output (category names obj_01..obj_30)
  ourstex_10k      the same spec plus CC0 surface textures and HDRIs

Instances are labelled from visible masks (mask_visib) when they have >= 100 visible
pixels, the same threshold our generator uses (output.min_visible_pixels).

Usage: python build_sets.py --tless ~/datasets/tless/tless --ours ~/exp_tless/ours --out ~/exp_tless/sets
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

TRAIN_SCENES = [2, 3, 5, 8, 12, 15, 16]   # together they contain all 30 objects
TEST_SCENES = [s for s in range(1, 21) if s not in TRAIN_SCENES]
MIN_PIXELS = 100
CATEGORIES = [{"id": i, "name": f"obj_{i:02d}", "supercategory": "tless"} for i in range(1, 31)]


def bop_images(split_dir: Path, scenes, rgb_ext=None):
    """Yield (image_path, [(obj_id, mask_path, visib_fract), ...]) for BOP scenes."""
    for s in scenes:
        sd = split_dir / f"{s:06d}"
        gt = json.loads((sd / "scene_gt.json").read_text())
        info = json.loads((sd / "scene_gt_info.json").read_text())
        for im_id, insts in gt.items():
            vis = [i.get("visib_fract") for i in info[im_id]]
            im_id = int(im_id)
            rgb = next((sd / "rgb").glob(f"{im_id:06d}.*")) if rgb_ext is None else sd / "rgb" / f"{im_id:06d}.{rgb_ext}"
            yield rgb, [(o["obj_id"], sd / "mask_visib" / f"{im_id:06d}_{k:06d}.png", vis[k]) for k, o in enumerate(insts)]


def coco_from_bop(items, name):
    images, anns = [], []
    for rgb, insts in items:
        iid = len(images) + 1
        w = h = None
        for obj_id, mp, vis in insts:
            m = np.asarray(Image.open(mp)) > 0
            h, w = m.shape
            if m.sum() < MIN_PIXELS:
                continue
            rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
            x, y, bw, bh = mask_utils.toBbox(rle).tolist()
            rle["counts"] = rle["counts"].decode()
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": obj_id, "segmentation": rle,
                         "area": float(mask_utils.area(rle)), "bbox": [x, y, bw, bh], "iscrowd": 0,
                         "visib_fract": vis})
        if w is None:
            w, h = Image.open(rgb).size
        images.append({"id": iid, "file_name": str(rgb), "width": w, "height": h})
    print(f"{name}: {len(images)} images, {len(anns)} instances")
    return {"images": images, "annotations": anns, "categories": CATEGORIES}


def coco_from_ours(root: Path, n=None):
    src = json.loads((root / "annotations" / "coco.json").read_text())
    remap = {c["id"]: int(c["name"].split("_")[1]) for c in src["categories"]}
    imgs = src["images"][:n] if n else src["images"]
    keep = {im["id"] for im in imgs}
    images = [{**im, "file_name": str(root / "images" / im["file_name"])} for im in imgs]
    anns = []
    for a in src["annotations"]:
        if a["image_id"] not in keep or a["area"] < MIN_PIXELS:
            continue
        seg = a["segmentation"]
        if isinstance(seg, dict) and isinstance(seg["counts"], list):  # uncompressed RLE -> compressed
            seg = mask_utils.frPyObjects(seg, *seg["size"])
            seg["counts"] = seg["counts"].decode()
        anns.append({**a, "id": len(anns) + 1, "category_id": remap[a["category_id"]], "segmentation": seg})
    print(f"ours: {len(images)} images, {len(anns)} instances")
    return {"images": images, "annotations": anns, "categories": CATEGORIES}


def subset(coco, n, seed):
    rng = random.Random(seed)
    imgs = rng.sample(coco["images"], n) if n < len(coco["images"]) else coco["images"]
    keep = {im["id"] for im in imgs}
    return {"images": imgs, "annotations": [a for a in coco["annotations"] if a["image_id"] in keep],
            "categories": CATEGORIES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tless", type=Path, required=True)
    ap.add_argument("--ours", type=Path)
    ap.add_argument("--ours-name", default="ours", help="set name prefix for --ours (ours, ourstex)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--n-synth", type=int, default=10000)
    ap.add_argument("--only", nargs="*", help="build only these sets")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    want = lambda k: not a.only or k in a.only  # noqa: E731

    def dump(c, k):  # atomic: running jobs may be reading these files
        tmp = a.out / f".{k}.json.tmp"
        tmp.write_text(json.dumps(c))
        tmp.replace(a.out / f"{k}.json")

    if want("real"):
        test = coco_from_bop(bop_images(a.tless / "test_primesense", TEST_SCENES), "real_test")
        pool = coco_from_bop(bop_images(a.tless / "test_primesense", TRAIN_SCENES), "real_pool")
        dump(test, "real_test")
        dump(pool, "real_pool")
        few = subset(pool, a.n_real, 0)
        dump(few, f"real_{a.n_real}")
        # validation for iterating on the generator: pool images not in the few-real set
        # (same scenes, so only valid for arms trained WITHOUT real images)
        used = {im["id"] for im in few["images"]}
        val = {"images": [im for im in pool["images"] if im["id"] not in used], "categories": CATEGORIES}
        keep = {im["id"] for im in val["images"]}
        val["annotations"] = [x for x in pool["annotations"] if x["image_id"] in keep]
        dump(val, "real_val")
    if want("pbr"):
        scenes = sorted(int(p.name) for p in (a.tless / "train_pbr").iterdir() if p.name.isdigit())
        items = list(bop_images(a.tless / "train_pbr", scenes, rgb_ext="jpg"))
        random.Random(0).shuffle(items)
        dump(coco_from_bop(items[:a.n_synth], "pbr"), f"pbr_{a.n_synth // 1000}k")
    if want("ours"):
        dump(coco_from_ours(a.ours, a.n_synth), f"{a.ours_name}_{a.n_synth // 1000}k")


if __name__ == "__main__":
    main()
