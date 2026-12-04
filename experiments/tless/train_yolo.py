"""Train YOLO11-seg on one arm with a fixed sample budget, then score it on real test scenes.

Every arm sees the same number of training samples (epochs = budget / arm size), uses the
same augmentation and keeps the last checkpoint (no test-set model selection).
Usage: python train_yolo.py --arm ours --yolo ~/exp_tless/yolo --sets ~/exp_tless/sets --runs ~/exp_tless/runs
"""
import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

from evaluate import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--yolo", type=Path, required=True)
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--budget", type=int, default=150_000, help="training samples seen")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-every", type=int, default=1, help="score every k-th test image")
    ap.add_argument("--eval-set", default="real_test", help="real_test (reported) or real_val (generator iteration)")
    ap.add_argument("--eval-only", action="store_true", help="skip training; re-score runs/<name>/weights/last.pt")
    a = ap.parse_args()

    from ultralytics import YOLO

    n = sum(1 for _ in open(a.yolo / f"{a.arm}.txt"))
    epochs = max(1, math.ceil(a.budget / n))
    name = f"yolo_{Path(a.model).stem}_{a.arm}_s{a.seed}"
    out = a.runs / name
    t0 = time.time()
    model = YOLO(a.model)
    if not a.eval_only:
        model.train(data=str(a.yolo / f"{a.arm}.yaml"), epochs=epochs, batch=a.batch, imgsz=a.imgsz,
                    seed=a.seed, deterministic=False, val=False, plots=False, workers=8,
                    project=str(a.runs), name=name, exist_ok=True, close_mosaic=0, verbose=False)
    train_s = time.time() - t0

    gt = json.loads((a.sets / f"{a.eval_set}.json").read_text())
    images = gt["images"][:: a.test_every]
    keep = {im["id"] for im in images}
    preds = []
    model = YOLO(str(out / "weights" / "last.pt"))
    for i in range(0, len(images), 32):
        batch = images[i:i + 32]
        for im, r in zip(batch, model.predict([x["file_name"] for x in batch], imgsz=a.imgsz, conf=0.001,
                                              max_det=100, retina_masks=True, verbose=False)):
            if r.masks is None:
                continue
            masks = r.masks.data.cpu().numpy().astype(np.uint8)
            for m, b, c, s in zip(masks, r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                  r.boxes.conf.cpu().numpy()):
                rle = mask_utils.encode(np.asfortranarray(m))
                rle["counts"] = rle["counts"].decode()
                preds.append({"image_id": im["id"], "category_id": int(c) + 1, "score": float(s),
                              "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                              "segmentation": rle})
    if a.test_every > 1:  # evaluate on the same image subset
        sub = {**gt, "images": images, "annotations": [x for x in gt["annotations"] if x["image_id"] in keep]}
        gt_path = out / f"{a.eval_set}_subset.json"
        gt_path.write_text(json.dumps(sub))
    else:
        gt_path = a.sets / f"{a.eval_set}.json"
    with gzip.open(out / f"predictions_{a.eval_set}.json.gz", "wt") as fh:
        json.dump(preds, fh)
    metrics = evaluate(gt_path, preds)
    if a.eval_only and (out / "metrics.json").exists():
        train_s = json.loads((out / "metrics.json").read_text())["train_minutes"] * 60
    metrics.update(model="yolo11s-seg", arm=a.arm, seed=a.seed, epochs=epochs, budget=a.budget,
                   train_minutes=round(train_s / 60, 1), test_images=len(images), eval_set=a.eval_set)
    (out / ("metrics.json" if a.eval_set == "real_test" else f"metrics_{a.eval_set}.json")).write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
