"""Render the README showcase images.

Builds a few simple machined parts (as glTF with metal/anodised materials),
renders a cluttered bin from an overhead and a wrist camera, and composes
the figures in docs/images/. Run from the repo root:

    python scripts/make_showcase.py [--frames 4] [--samples 96]   (writes docs/images/hero.jpg and modalities.jpg)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml
from PIL import Image

from synthesizer.pipeline import generate
from synthesizer.spec import DatasetSpec, resolve_paths
from synthesizer.visualize import load_coco, overlay

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "output" / "showcase"
IMAGES = ROOT / "docs" / "images"


def pbr(color, metallic, roughness):
    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=[int(c * 255) for c in color] + [255], metallicFactor=metallic, roughnessFactor=roughness
    )


def revolved(profile):
    """Solid of revolution around Z from (radius, z) points."""
    return trimesh.creation.revolve(np.array(profile, dtype=float), sections=64)


def parts() -> dict[str, tuple[trimesh.Trimesh, trimesh.visual.material.PBRMaterial]]:
    a = trimesh.creation.box(extents=(0.06, 0.04, 0.005)); a.apply_translation((0, 0, 0.0025))
    b = trimesh.creation.box(extents=(0.005, 0.04, 0.045)); b.apply_translation((0.0275, 0, 0.0275))
    bracket = trimesh.util.concatenate([a, b])
    bushing = revolved([(0.006, 0), (0.016, 0), (0.016, 0.004), (0.010, 0.004), (0.010, 0.025), (0.006, 0.025)])
    standoff = trimesh.creation.cylinder(radius=0.009, height=0.035, sections=6)
    washer = trimesh.creation.annulus(r_min=0.008, r_max=0.018, height=0.0025, sections=64)
    shaft = revolved([(0, 0), (0.007, 0), (0.007, 0.03), (0.0045, 0.03), (0.0045, 0.07), (0, 0.07)])
    steel, alu = pbr((0.62, 0.62, 0.64), 1.0, 0.35), pbr((0.75, 0.76, 0.78), 1.0, 0.25)
    brass, blue = pbr((0.78, 0.6, 0.3), 1.0, 0.3), pbr((0.1, 0.25, 0.65), 0.6, 0.35)
    return {"bracket": (bracket, steel), "bushing": (bushing, brass), "standoff": (standoff, blue),
            "washer": (washer, alu), "shaft": (shaft, steel)}


def write_parts() -> None:
    (WORK / "parts").mkdir(parents=True, exist_ok=True)
    for name, (mesh, mat) in parts().items():
        mesh.visual = trimesh.visual.TextureVisuals(material=mat)
        mesh.export(WORK / "parts" / f"{name}.glb")


def spec(frames: int, samples: int) -> DatasetSpec:
    data = {
        "name": "showcase", "seed": 3, "num_frames": frames, "output_dir": "dataset",
        "objects": [
            {"name": n, "category": n, "count": [2, 4],
             "source": {"file": f"parts/{n}.glb", "up_axis": "z"}}
            for n in ("bracket", "bushing", "standoff", "washer", "shaft")
        ],
        "distractors": {"count": [2, 5], "size": [0.02, 0.05], "aspect_jitter": 0.3,
                        "primitives": ["box", "sphere", "cone", "capsule"]},
        "workspace": {"type": "bin", "bin": {"inner_size": [0.3, 0.22], "wall_height": 0.1}},
        "cameras": [
            {"name": "overhead", "type": "fixed", "position": [0.0, -0.2, 0.47], "fov_deg": [44, 46]},
            {"name": "wrist", "type": "wrist", "distance": [0.16, 0.24], "approach_cone_deg": 30},
        ],
        "lighting": {"count": [2, 3], "irradiance": [1.5, 3.0]},
        "environment": {"hdri_dir": "@starter", "strength": [0.6, 1.2]},  # `synth assets fetch` first
        "render": {"resolution": [640, 480], "samples": samples, "sensor_noise": [1.0, 2.0]},
    }
    return resolve_paths(DatasetSpec.model_validate(data), WORK)


def colorize(ids: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(3)
    lut = rng.integers(40, 255, (int(ids.max()) + 1, 3)).astype(np.uint8)
    lut[0] = (20, 20, 24)
    return lut[ids]


def depth_color(depth_mm: np.ndarray) -> np.ndarray:
    d = depth_mm.astype(float)
    valid = d > 0
    lo, hi = np.percentile(d[valid], [1, 99]) if valid.any() else (0, 1)
    t = np.clip((d - lo) / max(hi - lo, 1), 0, 1)
    stops = np.array([[253, 231, 37], [53, 183, 121], [49, 104, 142], [68, 1, 84]], dtype=float)  # near=yellow
    x = t * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    f = (x - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    rgb[~valid] = (20, 20, 24)
    return rgb.astype(np.uint8)


HERO_FRAME = 1  # the frame that reads best; check after a re-render


def hero(root, coco, by_name, f: int) -> None:
    """hero.jpg: the same pile from the fixed and the wrist camera, each raw and labelled, with captions."""
    from PIL import ImageDraw, ImageFont

    rows = [overlay(root, by_name[f"{f:06d}_{cam}.png"], coco, caption=False) for cam in ("overhead", "wrist")]
    w, h = rows[0].width // 2, rows[0].height
    bar = 34
    out = Image.new("RGB", (w * 2, (h + bar) * 2), (24, 26, 30))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    titles = [("Fixed camera: render", "Fixed camera: labels"), ("Wrist camera: render", "Wrist camera: labels")]
    for r, (row, (t0, t1)) in enumerate(zip(rows, titles)):
        y = r * (h + bar)
        raw, lab = row.crop((0, 0, w, h)), row.crop((w, 0, 2 * w, h))
        out.paste(raw, (0, y + bar))
        out.paste(lab, (w, y + bar))
        draw.text((12, y + 8), t0, fill=(235, 237, 240), font=font)
        draw.text((w + 12, y + 8), t1, fill=(235, 237, 240), font=font)
    out.save(IMAGES / "hero.jpg", quality=88)


def compose(frames: int) -> None:
    root = WORK / "dataset"
    coco = load_coco(root)
    IMAGES.mkdir(parents=True, exist_ok=True)
    by_name = {im["file_name"]: im for im in coco["images"]}
    f = HERO_FRAME if HERO_FRAME < frames else 0
    hero(root, coco, by_name, f)
    # modalities: the hero frame, overhead camera
    stem = f"{f:06d}_overhead"
    rgb = np.array(Image.open(root / "images" / f"{stem}.png").convert("RGB"))
    inst = colorize(np.array(Image.open(root / "masks/instance" / f"{stem}.png")))
    sem = colorize(np.array(Image.open(root / "masks/semantic" / f"{stem}.png")))
    depth = depth_color(np.array(Image.open(root / "depth" / f"{stem}.png")))
    row = np.concatenate([rgb, inst, sem, depth], axis=1)
    Image.fromarray(row).resize((row.shape[1] // 2, row.shape[0] // 2)).save(IMAGES / "modalities.jpg", quality=88)
    print(json.dumps({"images": sorted(p.name for p in IMAGES.iterdir())}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--samples", type=int, default=96)
    args = ap.parse_args()
    write_parts()
    s = spec(args.frames, args.samples)
    (WORK / "showcase.yaml").write_text(yaml.safe_dump(s.model_dump(mode="json"), sort_keys=False))
    stats = generate(s, on_event=lambda e: e.get("type") == "image_done" and print(
        f"  {e['done']}/{e['total']} {e['camera']} {e['seconds']}s", flush=True))
    print(stats)
    compose(args.frames)


if __name__ == "__main__":
    main()
