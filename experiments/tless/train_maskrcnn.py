"""Mask R-CNN (torchvision) with a CNN or ViT backbone on one arm, scored on real test scenes.

  --backbone r50   ResNet-50-FPN v2, COCO-pretrained detector (CNN)
  --backbone vits  DINOv2 ViT-S/14 (timm) + ViTDet-style simple feature pyramid (ViT)

Same arms as to_yolo.ARMS, fixed sample budget, flip + colour jitter only, last checkpoint.
Usage: python train_maskrcnn.py --backbone vits --arm ours --sets ~/exp_tless/sets --runs ~/exp_tless/runs
"""
import argparse
import gzip
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from pycocotools import mask as mask_utils
from torchvision.models.detection import MaskRCNN, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import v2 as T

from evaluate import evaluate
from to_yolo import ARMS

NUM_CLASSES = 31  # background + 30 objects


class CocoSet(torch.utils.data.Dataset):
    def __init__(self, coco, train):
        self.images = coco["images"]
        self.anns = {}
        for a in coco["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)
        self.train = train
        self.jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.05)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        img = torchvision.transforms.functional.pil_to_tensor(Image.open(im["file_name"]).convert("RGB"))
        anns = self.anns.get(im["id"], [])
        masks = torch.from_numpy(np.stack([mask_utils.decode(a["segmentation"]) for a in anns])) if anns \
            else torch.zeros((0, img.shape[1], img.shape[2]), dtype=torch.uint8)
        boxes = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                              for a in anns], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)
        if self.train:
            img = self.jitter(img)
            if random.random() < 0.5:
                img, masks = img.flip(-1), masks.flip(-1)
                boxes = boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([img.shape[2], 0, img.shape[2], 0])
            keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
            boxes, labels, masks = boxes[keep], labels[keep], masks[keep]
        return img.float() / 255, {"boxes": boxes, "labels": labels, "masks": masks}, im["id"]


class ViTPyramid(nn.Module):
    """DINOv2 ViT-S/14 -> 4 levels (strides 7, 14, 28, 56) of 256 channels, as in ViTDet."""

    def __init__(self):
        super().__init__()
        import timm
        self.vit = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                     dynamic_img_size=True, num_classes=0)
        c = self.vit.embed_dim

        def head(*layers, cin):
            return nn.Sequential(*layers, nn.Conv2d(cin, 256, 1), nn.GroupNorm(32, 256),
                                 nn.Conv2d(256, 256, 3, padding=1), nn.GroupNorm(32, 256))
        self.levels = nn.ModuleList([
            head(nn.ConvTranspose2d(c, c // 2, 2, 2), cin=c // 2),   # stride 7
            head(nn.Identity(), cin=c),                               # 14
            head(nn.MaxPool2d(2), cin=c),                             # 28
            head(nn.MaxPool2d(4), cin=c),                             # 56
        ])
        self.out_channels = 256

    def forward(self, x):
        h, w = x.shape[-2] // 14, x.shape[-1] // 14
        tok = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]
        f = tok.transpose(1, 2).reshape(x.shape[0], -1, h, w)
        out = OrderedDict((str(i), lvl(f)) for i, lvl in enumerate(self.levels))
        out["pool"] = nn.functional.max_pool2d(out["3"], 1, 2)
        return out


def build(backbone):
    if backbone == "r50":
        m = maskrcnn_resnet50_fpn_v2(weights="DEFAULT", box_detections_per_img=100, box_score_thresh=0.001)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, NUM_CLASSES)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, NUM_CLASSES)
        return m
    anchors = AnchorGenerator(((16,), (32,), (64,), (128,), (256,)), ((0.5, 1.0, 2.0),) * 5)
    m = MaskRCNN(ViTPyramid(), num_classes=NUM_CLASSES, rpn_anchor_generator=anchors,
                 min_size=546, max_size=728, box_detections_per_img=100, box_score_thresh=0.001,
                 image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
    m.transform.size_divisible = 56
    return m


def collate(b):
    return tuple(zip(*b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["r50", "vits"], required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=40_000, help="training samples seen")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-every", type=int, default=1)
    ap.add_argument("--eval-set", default="real_test", help="real_test (reported) or real_val (generator iteration)")
    ap.add_argument("--eval-only", action="store_true", help="skip training; re-score runs/<name>/last.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = a.runs / f"mrcnn_{a.backbone}_{a.arm}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    parts = []
    for name, k in ARMS.get(a.arm, [(a.arm, 1)]):  # abl_* arms are a single set
        coco = json.loads((a.sets / f"{name}.json").read_text())
        parts += [CocoSet(coco, train=True)] * k
    data = torch.utils.data.ConcatDataset(parts)
    iters = math.ceil(a.budget / a.batch)
    sampler = torch.utils.data.RandomSampler(data, replacement=True, num_samples=iters * a.batch)
    loader = torch.utils.data.DataLoader(data, a.batch, sampler=sampler, num_workers=8, collate_fn=collate,
                                         persistent_workers=True)

    dev = torch.device("cuda")
    model = build(a.backbone).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    if a.backbone == "r50":
        opt = torch.optim.SGD(params, lr=0.02 * a.batch / 16, momentum=0.9, weight_decay=1e-4)
    else:
        vit = set(map(id, model.backbone.vit.parameters()))
        opt = torch.optim.AdamW([{"params": [p for p in params if id(p) in vit], "lr": 2e-5},
                                 {"params": [p for p in params if id(p) not in vit], "lr": 1e-4}],
                                weight_decay=0.05)
    base = [g["lr"] for g in opt.param_groups]
    warm = min(500, iters // 10)

    t0 = time.time()
    model.train()
    if a.eval_only:
        model.load_state_dict(torch.load(out / "last.pt", map_location=dev))
        loader = []
    for it, (imgs, tgts, _) in enumerate(loader):
        scale = min(1.0, (it + 1) / warm) * (0.1 if it >= 0.75 * iters else 1.0) * (0.1 if it >= 0.9 * iters else 1.0)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * scale
        imgs = [i.to(dev, non_blocking=True) for i in imgs]
        tgts = [{k: v.to(dev, non_blocking=True) for k, v in t.items()} for t in tgts]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = sum(model(imgs, tgts).values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        if it % 200 == 0:
            print(f"it {it}/{iters} loss {loss.item():.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
    train_s = time.time() - t0
    if a.eval_only:
        train_s = json.loads((out / "metrics.json").read_text())["train_minutes"] * 60
    else:
        torch.save(model.state_dict(), out / "last.pt")

    gt = json.loads((a.sets / f"{a.eval_set}.json").read_text())
    images = gt["images"][:: a.test_every]
    keep = {im["id"] for im in images}
    test = CocoSet({"images": images, "annotations": []}, train=False)
    tl = torch.utils.data.DataLoader(test, 8, num_workers=8, collate_fn=collate)
    model.eval()
    preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for imgs, _, ids in tl:
            for iid, r in zip(ids, model([i.to(dev) for i in imgs])):
                masks = (r["masks"][:, 0] > 0.5).cpu().numpy().astype(np.uint8)
                for m, b, c, s in zip(masks, r["boxes"].float().cpu().numpy(), r["labels"].cpu().numpy(),
                                      r["scores"].float().cpu().numpy()):
                    rle = mask_utils.encode(np.asfortranarray(m))
                    rle["counts"] = rle["counts"].decode()
                    preds.append({"image_id": iid, "category_id": int(c), "score": float(s),
                                  "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                                  "segmentation": rle})
    if a.test_every > 1:
        sub = {**gt, "images": images, "annotations": [x for x in gt["annotations"] if x["image_id"] in keep]}
        gt_path = out / f"{a.eval_set}_subset.json"
        gt_path.write_text(json.dumps(sub))
    else:
        gt_path = a.sets / f"{a.eval_set}.json"
    with gzip.open(out / f"predictions_{a.eval_set}.json.gz", "wt") as fh:
        json.dump(preds, fh)
    metrics = evaluate(gt_path, preds)
    metrics.update(model=f"maskrcnn_{a.backbone}", arm=a.arm, seed=a.seed, iters=iters, budget=a.budget,
                   train_minutes=round(train_s / 60, 1), test_images=len(images), eval_set=a.eval_set)
    (out / ("metrics.json" if a.eval_set == "real_test" else f"metrics_{a.eval_set}.json")).write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
