"""COCO box + mask mAP of a predictions file against the real T-LESS test scenes.

predictions: COCO results json ([{image_id, category_id, bbox, score, segmentation(RLE)}]),
with image_id taken from real_test.json.
Usage: python evaluate.py --gt ~/exp_tless/sets/real_test.json --pred preds.json --out metrics.json
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl"]


def evaluate(gt_path, preds):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
    out = {}
    if not preds:
        return {f"{t}_{n}": 0.0 for t in ("box", "mask") for n in NAMES}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(preds)
    for iou_type, key in (("bbox", "box"), ("segm", "mask")):
        e = COCOeval(gt, dt, iou_type)
        e.params.maxDets = [1, 10, 100]
        with contextlib.redirect_stdout(io.StringIO()):
            e.evaluate()
            e.accumulate()
            e.summarize()
        out.update({f"{key}_{n}": round(float(v) * 100, 2) for n, v in zip(NAMES, e.stats[:6])})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    m = evaluate(a.gt, json.loads(a.pred.read_text()))
    print(json.dumps(m, indent=1))
    if a.out:
        a.out.write_text(json.dumps(m, indent=1))
