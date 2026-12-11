"""Write a Synthesizer spec matched to T-LESS (Primesense test camera, 30 CAD parts).

Only dataset-wide capture facts are used: the 720x540 test crops, the Primesense focal
length, the ~0.8 m turntable distance and 15-75 deg elevations. No test labels.
Usage: python make_spec.py --tless ~/datasets/tless/tless --frames 10000 --out tless_ours.yaml
       python make_spec.py --tless ~/datasets/tless/tless --baseline --out tless_dense3.yaml

--baseline writes `dense3`, the spec that gained on every model family in the study
(learnings.md, observation 18): textures + HDRIs (the "@starter" pack unless --textures /
--hdris are given), sensor noise [1, 3], and 0-3 instances of each part.
"""
import argparse
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--tless", type=Path, required=True)
ap.add_argument("--frames", type=int, default=10000)
ap.add_argument("--out", type=Path, default=Path("tless_ours.yaml"))
ap.add_argument("--output-dir", default="datasets/tless_ours")
ap.add_argument("--textures", type=Path, help="folder of surface images (e.g. Poly Haven CC0)")
ap.add_argument("--hdris", type=Path, help="folder of .hdr environment maps")
ap.add_argument("--baseline", action="store_true", help="the dense3 spec (see docstring)")
a = ap.parse_args()

# test_primesense crops: fixed focal length, principal point varies by a few px per crop
W, H, FX, FY = 720, 540, 1075.65091572, 1073.90347929

objects = [{
    "name": f"obj_{i:02d}",
    "category": f"obj_{i:02d}",
    "source": {"file": str((a.tless / "models_cad" / f"obj_{i:06d}.ply").resolve()),
               "unit_scale": 0.001, "up_axis": "z"},
    "count": [0, 1],
    "material": "random",
} for i in range(1, 31)]

spec = {
    "name": "tless_ours",
    "seed": 2026,
    "num_frames": a.frames,
    "output_dir": a.output_dir,
    "objects": objects,
    "distractors": {"count": [3, 10], "size": [0.03, 0.15]},
    "workspace": {"type": "table", "spawn_area": [0.45, 0.45]},
    "physics": {"mode": "drop", "drop_height": [0.05, 0.3]},
    "randomization": {"views_per_scene": 5, "per_view": ["lighting", "environment"]},
    "lighting": {"count": [1, 4], "irradiance": [0.5, 6.0]},
    "environment": {"strength": [0.05, 0.8]},
    "cameras": [{
        "name": "primesense", "type": "wrist",
        "resolution": [W, H],
        "intrinsics": {"fx": FX, "fy": FY, "cx": W / 2, "cy": H / 2},
        "distance": [0.6, 1.0], "approach_cone_deg": 75, "target_jitter": 2.0,
    }],
    "render": {"samples": 64, "denoise": True, "device": "gpu"},
    "output": {"formats": ["coco"], "min_visible_pixels": 100, "min_visible_objects": 1},
}
tex = str(a.textures.resolve()) if a.textures else ("@starter" if a.baseline else None)
hdr = str(a.hdris.resolve()) if a.hdris else ("@starter" if a.baseline else None)
if tex:
    spec["workspace"]["surface"] = {"texture_dir": tex}
if hdr:
    spec["environment"]["hdri_dir"] = hdr
    spec["environment"]["strength"] = [0.3, 1.5]
if tex or hdr:
    spec["name"] += "_tex"
if a.baseline:
    spec["name"] = "tless_dense3"
    for o in objects:
        o["count"] = [0, 3]
    spec["render"]["sensor_noise"] = [1.0, 3.0]
a.out.write_text(yaml.safe_dump(spec, sort_keys=False))
print("wrote", a.out)
