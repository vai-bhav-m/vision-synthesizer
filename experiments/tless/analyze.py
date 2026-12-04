"""Diagnose WHY an arm scores what it does, to steer changes to the generator.

For every run with saved predictions it reports:
  * AP per object (box and mask), so weak parts stand out;
  * recall at IoU 0.5 by visible fraction (occlusion) and by object size;
  * what the confident predictions (score >= --score) are: correct, duplicate, wrong
    class, poor localisation, or background (no object there) -- plus the miss rate.
Then it compares arms of the same model side by side (analysis.md).

How to read it (each pattern suggests a generator change, tested on real_val first):
  background FPs high     -> backgrounds/distractors too unlike real clutter
  wrong class high        -> parts confused: shape/material cues, symmetric parts
  localisation high       -> mask/box edges: rendering sharpness, occlusion boundaries
  recall low when occluded -> piles not dense enough (count, spawn area, drop height)
  recall low for small     -> camera distance / resolution / blur mismatch
  one object far below    -> that part's mesh, material or frequency

Usage: python analyze.py --sets ~/exp_tless/sets --runs ~/exp_tless/runs --out .
"""
import argparse
import contextlib
import gzip
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

VIS_BINS = [(0.0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.01)]
SIZE_BINS = [("small <32²", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large >96²", 96 ** 2, 1e12)]
ERRORS = ["correct", "duplicate", "wrong_class", "localisation", "background"]


def per_object_ap(gt, preds, iou_type):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(preds)
        e = COCOeval(gt, dt, iou_type)
        e.evaluate()
        e.accumulate()
    p = e.eval["precision"][:, :, :, 0, 2]  # [iou, recall, class], area=all, maxDets=100
    out = {}
    for k, cid in enumerate(e.params.catIds):
        v = p[:, :, k]
        out[int(cid)] = round(float(v[v > -1].mean()) * 100, 1) if (v > -1).any() else None
    return out


def match_analysis(gt_coco, preds, score_thr):
    gts = defaultdict(list)
    for a in gt_coco["annotations"]:
        gts[a["image_id"]].append(a)
    dts = defaultdict(list)
    for p in preds:
        if p["score"] >= score_thr:
            dts[p["image_id"]].append(p)
    errors = Counter()
    found = {}
    for iid, g in gts.items():
        d = sorted(dts.get(iid, []), key=lambda x: -x["score"])
        if not d:
            for a in g:
                found[a["id"]] = False
            continue
        ious = mask_utils.iou([x["bbox"] for x in d], [a["bbox"] for a in g], [0] * len(g))
        ious = np.asarray(ious).reshape(len(d), len(g))
        taken = set()
        for i, x in enumerate(d):
            same = [j for j, a in enumerate(g) if a["category_id"] == x["category_id"]]
            best_same = max(same, key=lambda j: ious[i, j]) if same else None
            if best_same is not None and ious[i, best_same] >= 0.5:
                if best_same in taken:
                    errors["duplicate"] += 1
                else:
                    taken.add(best_same)
                    errors["correct"] += 1
            elif ious[i].max() >= 0.5:
                errors["wrong_class"] += 1
            elif best_same is not None and ious[i, best_same] >= 0.1:
                errors["localisation"] += 1
            else:
                errors["background"] += 1
        for j, a in enumerate(g):
            found[a["id"]] = j in taken
    for iid, d in dts.items():  # predictions on images without any labelled object
        if iid not in gts:
            errors["background"] += len(d)
    n_pred = sum(errors.values()) or 1
    anns = {a["id"]: a for a in gt_coco["annotations"]}
    by_vis, by_size = {}, {}
    for lo, hi in VIS_BINS:
        ids = [i for i, a in anns.items() if a.get("visib_fract") is not None and lo <= a["visib_fract"] < hi]
        by_vis[f"{lo:.1f}-{min(hi, 1):.1f}"] = (round(100 * np.mean([found[i] for i in ids]), 1), len(ids)) if ids else None
    for name, lo, hi in SIZE_BINS:
        ids = [i for i, a in anns.items() if lo <= a["area"] < hi]
        by_size[name] = (round(100 * np.mean([found[i] for i in ids]), 1), len(ids)) if ids else None
    return {
        "score_threshold": score_thr,
        "predictions": sum(errors.values()),
        "error_mix_pct": {k: round(100 * errors[k] / n_pred, 1) for k in ERRORS},
        "recall_pct": round(100 * np.mean(list(found.values())), 1),
        "recall_by_visible_fraction": by_vis,
        "recall_by_size": by_size,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--eval-set", default="real_test")
    ap.add_argument("--score", type=float, default=0.3, help="confidence threshold for the error mix")
    a = ap.parse_args()
    gt_json = json.loads((a.sets / f"{a.eval_set}.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(a.sets / f"{a.eval_set}.json"))

    results = {}
    for pf in sorted(a.runs.glob(f"*/predictions_{a.eval_set}.json.gz")):
        mf = pf.parent / ("metrics.json" if a.eval_set == "real_test" else f"metrics_{a.eval_set}.json")
        meta = json.loads(mf.read_text()) if mf.exists() else {}
        if meta.get("test_images", len(gt_json["images"])) != len(gt_json["images"]):
            continue  # scored on a subset; skip
        with gzip.open(pf, "rt") as fh:
            preds = json.load(fh)
        r = {"model": meta.get("model"), "arm": meta.get("arm"), "seed": meta.get("seed"),
             "ap_per_object_box": per_object_ap(gt, preds, "bbox"),
             "ap_per_object_mask": per_object_ap(gt, preds, "segm"),
             **match_analysis(gt_json, preds, a.score)}
        (pf.parent / f"analysis_{a.eval_set}.json").write_text(json.dumps(r, indent=1))
        results[pf.parent.name] = r
        print("analysed", pf.parent.name)
    (a.out / f"analysis_{a.eval_set}.json").write_text(json.dumps(results, indent=1))

    lines = [f"# Diagnostics ({a.eval_set})", "",
             f"Generated by `analyze.py`. Error mix = share of predictions with score ≥ {a.score}.", ""]
    by_model = defaultdict(list)
    for name, r in results.items():
        by_model[r["model"]].append(r)
    for model, rs in by_model.items():
        rs.sort(key=lambda r: (r["arm"] or "", r["seed"] or 0))
        lines += [f"## {model}", "", "| arm | recall | " + " | ".join(ERRORS) + " |", "|---" * (len(ERRORS) + 2) + "|"]
        for r in rs:
            lines.append(f"| {r['arm']} | {r['recall_pct']} | " + " | ".join(str(r["error_mix_pct"][k]) for k in ERRORS) + " |")
        vis_keys = [f"{lo:.1f}-{min(hi, 1):.1f}" for lo, hi in VIS_BINS]
        lines += ["", "Recall (%) by visible fraction and size:", "",
                  "| arm | " + " | ".join(f"vis {k}" for k in vis_keys) + " | " + " | ".join(n for n, _, _ in SIZE_BINS) + " |",
                  "|---" * (len(vis_keys) + len(SIZE_BINS) + 1) + "|"]
        for r in rs:
            v = [str(r["recall_by_visible_fraction"][k][0]) if r["recall_by_visible_fraction"][k] else "–" for k in vis_keys]
            s = [str(r["recall_by_size"][n][0]) if r["recall_by_size"][n] else "–" for n, _, _ in SIZE_BINS]
            lines.append(f"| {r['arm']} | " + " | ".join(v + s) + " |")
        arms = [r["arm"] for r in rs]
        lines += ["", "Mask AP per object:", "", "| object | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
        for cid in range(1, 31):
            vals = [r["ap_per_object_mask"].get(cid) for r in rs]
            lines.append(f"| obj_{cid:02d} | " + " | ".join("–" if v is None else f"{v:.1f}" for v in vals) + " |")
        lines.append("")
    (a.out / f"analysis_{a.eval_set}.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
