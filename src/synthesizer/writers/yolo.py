"""YOLO (Ultralytics) detection export: one .txt per image plus data.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml


def write_yolo(records: list[dict], categories: list[str], root: Path) -> None:
    labels = root / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    for r in records:
        w, h = r["width"], r["height"]
        lines = []
        for inst in r["instances"]:
            x, y, bw, bh = inst["bbox"]
            lines.append(
                f"{inst['category_id'] - 1} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                f"{bw / w:.6f} {bh / h:.6f}"
            )
        (labels / (Path(r["file_name"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    data = {
        "path": str(root.resolve()),
        "train": "images",
        "val": "images",
        "names": {i: c for i, c in enumerate(categories)},
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
