"""End-to-end generation: spec -> assets -> layouts -> backend -> dataset files.

Generation is resumable: frames whose images already exist are skipped, and
because every frame is seeded by (seed, index), frame ranges can be rendered
separately (for example on several machines) and merged into one folder.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

import yaml

from .assets import prepare_assets
from .backends import FrameTask, RenderJob, get_backend
from .layout import LayoutSampler
from .spec import DatasetSpec
from .writers import finalize, image_stem

EventHandler = Callable[[dict], None]


def clear_renders(root: Path) -> None:
    """Delete a dataset folder's renders and labels but keep its asset cache."""
    if Path(root).is_dir():
        for child in Path(root).iterdir():
            if child.name != "_assets":
                shutil.rmtree(child) if child.is_dir() else child.unlink()


def generate(
    spec: DatasetSpec,
    *,
    start: int = 0,
    count: int | None = None,
    backend_options: dict | None = None,
    on_event: EventHandler = lambda e: None,
    finalize_output: bool = True,
) -> dict:
    root = Path(spec.output_dir)
    for sub in ("images", "_raw", "_layouts"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "spec.yaml").write_text(yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False))

    backend = get_backend(spec.backend, **(backend_options or {}))
    status = backend.status()
    if not status.available:
        raise RuntimeError(status.detail)
    on_event({"type": "backend", "name": backend.name, "detail": status.detail})

    assets = prepare_assets(spec, root / "_assets")
    on_event({"type": "assets_ready", "count": len(assets.all())})

    sampler = LayoutSampler(spec, assets)
    end = spec.num_frames if count is None else min(spec.num_frames, start + count)
    tasks = []
    for i in range(start, end):
        outputs = {
            c.name: {
                "image": root / "images" / f"{image_stem(i, c.name)}.png",
                "raw": root / "_raw" / f"{image_stem(i, c.name)}.npz",
            }
            for c in spec.cameras
        }
        done = all(
            o["image"].is_file()
            and (o["raw"].is_file() or (root / "masks/instance" / o["image"].name).is_file())
            for o in outputs.values()
        )
        if done:
            continue
        layout_path = root / "_layouts" / f"{i:06d}.json"
        layout_path.write_text(json.dumps(sampler.sample_frame(i)))
        tasks.append(FrameTask(i, layout_path, outputs))
        on_event({"type": "layout_done", "frame": i})

    on_event({"type": "render_start", "frames": len(tasks), "images": len(tasks) * len(spec.cameras)})
    if tasks:
        job = RenderJob(
            assets={a.name: a.path for a in assets.all()},
            render=spec.render.model_dump(mode="json"),
            frames=tasks,
            workdir=root / "_raw",
        )
        backend.render(job, on_event)

    if not finalize_output:  # parallel shards: run `synth finalize` once at the end
        on_event({"type": "finished_shard", "frames": len(tasks)})
        return {}
    stats = finalize(spec, root)
    (root / "annotations" / "stats.json").write_text(json.dumps(stats, indent=2))
    on_event({"type": "finished", **stats})
    return stats
