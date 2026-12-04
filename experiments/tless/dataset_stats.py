"""Compare training sets with REAL images before training anything.

For each set (default: real_pool, pbr_10k, ours_10k, ourstex_10k) on a fixed sample:
  * labels: instances per image, visible area, visible fraction (BOP sets), class balance;
  * images: brightness, contrast, saturation, sharpness (Laplacian variance), noise sigma;
  * domain gap: KID between DINOv2 ViT-S features of the set and of real_pool
    (lower = closer to real; KID x 1000 reported).
The real reference is the real train pool, never the test scenes.

Each mismatch maps to a spec knob: brightness/contrast -> lighting.irradiance and
environment.strength; sharpness/noise -> render settings (no blur or sensor-noise
option exists yet); instances/visibility -> object counts, spawn_area, drop_height;
saturation -> material colours.

Usage: python dataset_stats.py --sets ~/exp_tless/sets --out . [--names real_pool pbr_10k ours_10k]
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

DEFAULT = ["real_pool", "pbr_10k", "ours_10k", "ourstex_10k"]


def noise_sigma(gray):
    """Immerkær's fast noise estimate (std of a Laplacian-difference kernel)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = gray.shape
    conv = cv2.filter2D(gray.astype(np.float32), -1, k)
    return float(np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))


def image_stats(paths):
    rows = []
    for p in paths:
        bgr = cv2.imread(p)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        rows.append([gray.mean(), gray.std(), hsv[..., 1].mean(), cv2.Laplacian(gray, cv2.CV_64F).var(),
                     noise_sigma(gray)])
    a = np.array(rows)
    return {k: [round(float(np.median(a[:, i])), 1), round(float(np.percentile(a[:, i], 10)), 1),
                round(float(np.percentile(a[:, i], 90)), 1)]
            for i, k in enumerate(["brightness", "contrast", "saturation", "sharpness", "noise_sigma"])}


def label_stats(coco, ids):
    anns = [a for a in coco["annotations"] if a["image_id"] in ids]
    counts = {}
    for a in anns:
        counts[a["image_id"]] = counts.get(a["image_id"], 0) + 1
    per_img = np.array([counts.get(i, 0) for i in ids])
    areas = np.array([a["area"] for a in anns])
    vis = np.array([a["visib_fract"] for a in anns if a.get("visib_fract") is not None])
    cls = np.bincount([a["category_id"] for a in anns], minlength=31)[1:]
    q = lambda x: [round(float(np.median(x)), 2), round(float(np.percentile(x, 10)), 2),  # noqa: E731
                   round(float(np.percentile(x, 90)), 2)] if len(x) else None
    return {"instances_per_image": q(per_img), "visible_area_px": q(areas), "visible_fraction": q(vis),
            "class_share_min_max_pct": [round(100 * cls.min() / cls.sum(), 2), round(100 * cls.max() / cls.sum(), 2)]}


@torch.no_grad()
def features(paths, model, dev):
    import torchvision.transforms.functional as F
    from PIL import Image
    out = []
    for i in range(0, len(paths), 32):
        batch = [F.normalize(F.to_tensor(Image.open(p).convert("RGB").resize((224, 224))),
                             [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) for p in paths[i:i + 32]]
        out.append(model(torch.stack(batch).to(dev)).float().cpu())
    f = torch.cat(out).numpy().astype(np.float64)
    return f / np.linalg.norm(f, axis=1, keepdims=True)  # unit length: DINOv2 norms are large


def kid(x, y, subsets=20, size=300, seed=0):
    """Kernel Inception Distance (cubic polynomial kernel), here on unit-norm DINOv2 features."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(subsets):
        a, b = x[rng.choice(len(x), size, replace=False)], y[rng.choice(len(y), size, replace=False)]
        kxx, kyy, kxy = (a @ a.T + 1) ** 3, (b @ b.T + 1) ** 3, (a @ b.T + 1) ** 3  # unit-norm features
        m = size
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return round(float(np.mean(vals)) * 1000, 2), round(float(np.std(vals)) * 1000, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--names", nargs="*", default=DEFAULT)
    ap.add_argument("--n", type=int, default=1000, help="images sampled per set")
    a = ap.parse_args()
    import timm
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                              img_size=224).to(dev).eval()

    stats, feats = {}, {}
    for name in a.names:
        f = a.sets / f"{name}.json"
        if not f.exists():
            print("skip", name)
            continue
        coco = json.loads(f.read_text())
        imgs = random.Random(0).sample(coco["images"], min(a.n, len(coco["images"])))
        paths = [im["file_name"] for im in imgs]
        stats[name] = {"images": len(imgs), **label_stats(coco, {im["id"] for im in imgs}), **image_stats(paths)}
        feats[name] = features(paths, model, dev)
        print("done", name)
    ref = "real_pool"
    for name in stats:
        stats[name]["kid_vs_real_x1000"] = None if name == ref else kid(feats[name], feats[ref])
    (a.out / "dataset_stats.json").write_text(json.dumps(stats, indent=1))

    keys = ["kid_vs_real_x1000", "instances_per_image", "visible_area_px", "visible_fraction",
            "class_share_min_max_pct", "brightness", "contrast", "saturation", "sharpness", "noise_sigma"]
    lines = ["# Training data vs real images", "",
             "Generated by `dataset_stats.py` on a fixed sample per set. Values: median [p10, p90].",
             "Real reference: the real train pool (test scenes excluded). KID: unit-norm DINOv2 ViT-S features, cubic kernel, ×1000, mean (std).", "",
             "| statistic | " + " | ".join(stats) + " |", "|---" * (len(stats) + 1) + "|"]
    for k in keys:
        cells = []
        for n in stats:
            v = stats[n].get(k)
            if v is None:
                cells.append("–")
            elif k == "kid_vs_real_x1000":
                cells.append(f"{v[0]} ({v[1]})")
            elif k == "class_share_min_max_pct":
                cells.append(f"{v[0]}–{v[1]}%")
            else:
                cells.append(f"{v[0]} [{v[1]}, {v[2]}]")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    (a.out / "dataset_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
