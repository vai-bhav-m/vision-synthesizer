"""MCP server: lets AI assistants design, preview and generate datasets.

Run with ``synth mcp --workspace DIR [--read-dir DIR ...]`` (stdio transport).

Safety rules enforced here, not left to the model:
* files are written only inside the workspace; extra folders are read-only;
* a full generation run is refused unless that exact scene content has been
  previewed and the caller states the user approved it;
* one generation job runs at a time.
"""

from __future__ import annotations

import asyncio
import json
import queue
import random
from importlib.resources import files
from pathlib import Path
from typing import Any, Callable

import yaml
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__
from .backends import BackendError, get_backend
from .jobs import JobError, JobManager
from .estimate import asset_seconds, benchmark, estimate
from .preview import mesh_report, thumbnail_spec
from .preview import render_preview as _render_preview
from .spec import MESH_SUFFIXES, json_schema
from .visualize import load_coco, overlay, to_png
from .workspace import Workspace, WorkspaceError, content_hash

INSTRUCTIONS = """\
Synthesizer generates labelled synthetic images for training computer-vision models
(detection, instance/semantic segmentation, depth, 6D pose) for robot pick-and-place.

Recommended workflow:
1. Call workspace_info to see existing specs, assets, datasets and jobs.
2. Ask the user what they want to detect, which cameras (fixed over the workspace and/or
   wrist-mounted), table or bin, how cluttered, and roughly how many images.
3. If the user only has photos of an object, create_asset_from_image turns one into a mesh
   (needs their own image-to-3D server; ask for the object's real size).
   For each user mesh call inspect_asset; confirm units and up axis with the user if the
   guess is uncertain (the 'front' thumbnail should show the object standing the right way up).
4. Start from list_templates and get_spec_guide; write the spec; save_spec validates it.
5. Call render_preview and SHOW THE USER the returned images. Ask whether objects, clutter,
   lighting and camera views look right; iterate on the spec.
6. Tell the user how long the full run will take (render_preview returns a rough estimate;
   estimate_time measures one full-quality frame for a firmer number, worth it for long runs).
   Suggest fewer samples, lower resolution or more views_per_scene if it is too slow.
7. Only when the user explicitly approves, call start_generation with user_approved=true.
   Then use job_status to report progress, and dataset_summary when it finishes.
Spec paths are relative to the workspace root. Never invent file paths: use workspace_info.
"""

SPEC_GUIDE = (
    "Conventions: metres, Z up, workspace surface at z=0 centred on the origin.\n"
    "Ranges are [min, max]; a single number means a fixed value.\n"
    "objects: labelled targets (primitive shape or mesh file, count range, size = longest side in m).\n"
    "distractors: unlabelled clutter (primitives that differ from targets, optional asset_dir).\n"
    "workspace: table or bin; spawn_area / bin.inner_size bound where objects land.\n"
    "physics.mode: drop (realistic piles, MuJoCo) or place (upright, no overlaps).\n"
    "cameras: 'fixed' (position + look_at + jitter) and/or 'wrist' (close top-down approach to a\n"
    "  random object, distance range in m). Use intrinsics + resolution to match a real camera.\n"
    "lighting.irradiance: total light at the workspace; environment.hdri_dir / surface.texture_dir add realism\n"
    "  (strongly recommended; '@starter' = free CC0 pack, if the user ran `synth assets fetch`).\n"
    "objects[].material: keep | random | ranges {hue, saturation, value, roughness, metallic} for a material family | a list of these (one picked per instance).\n"
    "render.sensor_noise: [min, max] pixel noise std (8-bit levels) added after rendering.\n"
    "physics.collision: auto|hull|decompose; decompose (CoACD) lets hollow/hooked parts nest and tangle.\n"
    "randomization.views_per_scene: render each physics scene this many times (much faster);\n"
    "  cameras change every view, plus randomization.per_view items (lighting, environment,\n"
    "  surface, materials); the rest stays fixed per scene.\n"
    "render: resolution, samples (quality vs speed), device auto|cpu|gpu.\n"
    "output.formats: coco, yolo, bop (BOP needs a single fixed size per object).\n"
    "Each frame is rendered by every camera: images = num_frames x cameras.\n"
    "Typical pick-and-place parts are 0.02-0.3 m; fixed cameras 0.5-1.2 m above the table;\n"
    "wrist cameras 0.15-0.5 m from objects.\n"
)


ERRORS = (WorkspaceError, JobError, BackendError, RuntimeError, ValueError, FileNotFoundError)


def _template_texts() -> dict[str, str]:
    pkg = files("synthesizer.templates")
    return {p.name[:-5]: p.read_text() for p in pkg.iterdir() if p.name.endswith(".yaml")}


async def _run_with_progress(ctx: Context | None, fn: Callable[[Callable[[dict], None]], Any]) -> Any:
    """Run blocking work in a thread, forwarding its events as MCP progress."""
    events: queue.Queue = queue.Queue()
    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(None, fn, events.put)
    while not fut.done():
        await asyncio.sleep(0.5)
        while not events.empty():
            e = events.get()
            if ctx is None:
                continue
            if e.get("type") == "image_done" and e.get("total"):
                await ctx.report_progress(e["done"], e["total"], f"rendered {e['frame']} {e['camera']}")
            elif e.get("type") == "progress":
                await ctx.report_progress(round(e["fraction"] * 100), 100, e.get("message") or "working")
            elif e.get("type") in ("assets_ready", "render_start"):
                await ctx.report_progress(0, None, e["type"].replace("_", " "))
    return fut.result()


def stored_estimate(ws: Workspace, spec, num_frames: int | None = None) -> dict | None:
    """Best stored timing for this spec content: a benchmark beats a preview."""
    h = content_hash(spec)
    for path in (ws.root / "previews" / f"{h}_benchmark" / "_timing.json",
                 ws.root / "previews" / h / "_timing.json"):
        if path.is_file():
            timing = json.loads(path.read_text())
            return estimate(spec, timing, asset_seconds(path.parent / "_assets"), num_frames)
    return None


def build_server(workspace: Workspace) -> MCPServer:
    ws = workspace
    jobs = JobManager(ws.root / "jobs")
    server = MCPServer("synthesizer", instructions=INSTRUCTIONS, version=__version__)

    def preview_dir(spec) -> Path:
        return ws.root / "previews" / content_hash(spec)

    # ----------------------------------------------------------- discovery
    @server.tool()
    def workspace_info() -> dict:
        """List the workspace: saved specs (with preview status), mesh files available
        under assets/ and the read-only folders, generated datasets, and recent jobs."""
        specs = []
        for name in ws.spec_names():
            try:
                spec = ws.load_spec(name)
                specs.append({"name": name, "num_frames": spec.num_frames,
                              "cameras": [c.name for c in spec.cameras],
                              "previewed": (preview_dir(spec) / "_preview_ok.json").is_file()})
            except ERRORS as e:
                specs.append({"name": name, "error": str(e)})
        meshes = []
        for base in [ws.root / "assets", *ws.read_dirs]:
            meshes += [str(p) for p in sorted(base.rglob("*")) if p.suffix.lower() in MESH_SUFFIXES][:200]
        datasets = []
        for d in sorted((ws.root / "datasets").iterdir()):
            stats = d / "annotations" / "stats.json"
            datasets.append({"name": d.name, **(json.loads(stats.read_text()) if stats.is_file() else {})})
        return {
            "workspace": str(ws.root),
            "read_only_folders": [str(d) for d in ws.read_dirs],
            "specs": specs,
            "mesh_files": meshes,
            "datasets": datasets,
            "jobs": jobs.list()[:5],
        }

    @server.tool()
    def get_spec_guide(include_schema: bool = True) -> str:
        """Explain the dataset spec format: conventions, the sections and their effect,
        and (optionally) the full JSON schema. Read this before writing a spec."""
        guide = SPEC_GUIDE
        if include_schema:
            guide += "\nJSON schema:\n" + json.dumps(json_schema())
        return guide

    @server.tool()
    def list_templates() -> dict:
        """Return the built-in example specs (YAML) to start from."""
        return _template_texts()

    @server.tool()
    async def inspect_asset(path: str, ctx: Context, up_axis: str | None = None,
                            unit_scale: float | None = None) -> list:
        """Inspect a mesh file: size in the file's units, guessed units and up axis, vertex
        count, textures, plus two thumbnails (front and top) rendered with the given or
        guessed up_axis ('y' or 'z') and unit_scale (e.g. 0.001 for mm). If the front view
        shows the object lying on its side, try the other up_axis."""
        try:
            p = ws.readable(path)
            if not p.is_file():
                raise WorkspaceError(f"no such file: {p}")
            report = mesh_report(p)
            up = up_axis or report["default_up_axis"]
            scale = unit_scale or report["guessed_unit_scale"]
            size_m = max(report["extents_in_file_units"]) * scale
            out = ws.root / "previews" / f"_inspect_{p.stem}_{up}_{scale:g}"
            spec = thumbnail_spec(p, up, scale, out, size_m)
            images, _ = await _run_with_progress(ctx, lambda ev: _render_preview(spec, out, 1, ev))
        except ERRORS as e:
            raise ToolError(str(e)) from None
        report.update({"rendered_with": {"up_axis": up, "unit_scale": scale, "longest_side_m": round(size_m, 4)}})
        return [json.dumps(report, indent=1)] + [Image(data=to_png(img, 720), format="png") for _, img in images]

    # ----------------------------------------------------------- resources
    # The same reference material as tools, for clients that read resources.
    @server.resource("synth://guide", name="spec-guide", mime_type="text/plain",
                     description="How to write a Synthesizer dataset spec")
    def guide_resource() -> str:
        return SPEC_GUIDE

    @server.resource("synth://schema", name="spec-schema", mime_type="application/json",
                     description="JSON schema of the dataset spec")
    def schema_resource() -> str:
        return json.dumps(json_schema())

    for _name, _text in _template_texts().items():
        server.resource(f"synth://templates/{_name}", name=f"template-{_name}", mime_type="application/yaml",
                        description=f"Example spec: {_name}")((lambda t: lambda: t)(_text))

    # --------------------------------------------------------------- specs
    @server.tool()
    def validate_spec(spec_yaml: str) -> dict:
        """Check a spec (YAML text) without saving it. Returns a summary or the problems."""
        try:
            spec = ws.parse_spec(spec_yaml)
        except ERRORS as e:
            return {"valid": False, "problems": str(e)}
        return {"valid": True, "name": spec.name, "images": spec.num_frames * len(spec.cameras),
                "categories": spec.categories(), "output_dir": str(spec.output_dir)}

    @server.tool()
    def save_spec(name: str, spec_yaml: str) -> dict:
        """Validate a spec and save it as <workspace>/<name>.yaml (overwrites). If output_dir is
        omitted it defaults to datasets/<spec name>."""
        try:
            spec = ws.parse_spec(spec_yaml)
            path = ws.spec_path(name)
        except ERRORS as e:
            raise ToolError(str(e)) from None
        path.write_text(spec_yaml)
        previewed = (preview_dir(spec) / "_preview_ok.json").is_file()
        return {"saved": str(path), "images": spec.num_frames * len(spec.cameras),
                "previewed": previewed,
                "next": "call render_preview" if not previewed else "preview exists for this content"}

    @server.tool()
    def read_spec(name: str) -> str:
        """Return the YAML text of a saved spec."""
        try:
            return ws.spec_path(name).read_text()
        except (WorkspaceError, FileNotFoundError) as e:
            raise ToolError(str(e)) from None

    @server.tool()
    async def create_asset_from_image(image_path: str, name: str, ctx: Context,
                                      mask_path: str | None = None, size_m: float | None = None,
                                      seed: int | None = None) -> dict:
        """Turn a photo of ONE object into a mesh at assets/<name>.glb with the user's
        image-to-3D server (SAM 3D or compatible; URL from $SYNTH_IMAGE_TO_3D_URL).
        The photo needs a transparent background or a mask_path (white = object).
        Models can't know real size: ask the user for the longest side and pass size_m.
        Can take minutes. Afterwards call inspect_asset on the result and show the user."""
        from .image_to_3d import ImageTo3DError, image_to_3d, rescale_glb
        from .workspace import NAME_RE

        if not NAME_RE.match(name):
            raise ToolError(f"invalid asset name {name!r}: use letters, digits, '_' or '-'")
        try:
            image = ws.readable(image_path)
            mask = ws.readable(mask_path) if mask_path else None
            out = ws.writable(ws.root / "assets" / f"{name}.glb")
            if out.exists():
                raise WorkspaceError(f"{out} already exists; choose another name")
            options = {"seed": seed} if seed is not None else {}

            def run(ev):
                meta = image_to_3d(image, out, mask=mask, options=options,
                                   on_progress=lambda f, m: ev({"type": "progress", "fraction": f, "message": m}))
                return {**meta, **rescale_glb(out, size_m)} if size_m else meta

            meta = await _run_with_progress(ctx, run)
        except ImageTo3DError as e:
            raise ToolError(str(e)) from None
        except ERRORS as e:
            raise ToolError(str(e)) from None
        return {
            "asset": str(out.relative_to(ws.root)), "model": meta.get("model"), "licence": meta.get("licence"),
            "scale_known": meta.get("scale_known"),
            "next": "call inspect_asset on it; use source.file with up_axis 'y'"
                    + ("" if meta.get("scale_known") else " and set the object's size (real size unknown)"),
        }

    # ------------------------------------------------------------- preview
    @server.tool()
    async def render_preview(spec_name: str, ctx: Context, frames: int = 2) -> list:
        """Render a few low-resolution, low-sample frames of a saved spec (every camera) and
        return each image next to a copy with its labels drawn on (masks, boxes, class names).
        Show these to the user before any full generation. Takes ~10-60 s on CPU."""
        frames = max(1, min(frames, 6))
        try:
            spec = ws.load_spec(spec_name)
            out = preview_dir(spec)
            images, stats = await _run_with_progress(ctx, lambda ev: _render_preview(spec, out, frames, ev))
        except ERRORS as e:
            raise ToolError(str(e)) from None
        (out / "_preview_ok.json").write_text(json.dumps({"spec": spec_name}))
        (out / "_timing.json").write_text(json.dumps(stats["timing"]))
        summary = {
            "spec": spec_name, "preview_images": len(images), "annotations": stats["annotations"],
            "per_category": stats["per_category"], "images_without_targets": stats["empty_images"],
            "full_run_would_render": spec.num_frames * len(spec.cameras),
            "estimated_time": stats["estimate"],
            "note": "Previews use lower resolution and samples than the full run.",
        }
        return [json.dumps(summary, indent=1)] + [Image(data=to_png(img), format="png") for _, img in images]

    def known_estimate(spec, num_frames: int | None = None) -> dict | None:
        return stored_estimate(ws, spec, num_frames)

    def benchmark_dir(spec) -> Path:
        return ws.root / "previews" / f"{content_hash(spec)}_benchmark"

    @server.tool()
    async def estimate_time(spec_name: str, ctx: Context, num_frames: int | None = None) -> dict:
        """Measure how long the full run will take: renders ONE frame (every camera) at the
        spec's full resolution and samples, times it with the physics, and extrapolates.
        Takes as long as one real frame (seconds on a GPU, a minute or more on a CPU).
        num_frames optionally overrides the spec's frame count."""
        try:
            spec = ws.load_spec(spec_name)
            out = benchmark_dir(spec)
            timing, est = await _run_with_progress(ctx, lambda ev: benchmark(spec, out, ev))
        except ERRORS as e:
            raise ToolError(str(e)) from None
        (out / "_timing.json").write_text(json.dumps(timing))
        return estimate(spec, timing, asset_seconds(out / "_assets"), num_frames) if num_frames else est

    # ---------------------------------------------------------- generation
    @server.tool()
    def start_generation(spec_name: str, user_approved: bool, num_frames: int | None = None) -> dict:
        """Start full dataset generation for a saved spec as a background job.
        Only call this after showing the user a preview of this spec AND the user explicitly
        said to go ahead; pass user_approved=true only in that case. Refused if the spec's
        content changed since its last preview. num_frames optionally overrides the spec."""
        try:
            spec = ws.load_spec(spec_name)
        except ERRORS as e:
            raise ToolError(str(e)) from None
        if not (preview_dir(spec) / "_preview_ok.json").is_file():
            raise ToolError("no preview for this spec's current content: call render_preview, "
                            "show the images to the user and get their approval first")
        if not user_approved:
            raise ToolError("the user has not approved: show the preview and ask before starting")
        try:
            job = jobs.start(ws.spec_path(spec_name), spec_name, Path(spec.output_dir), num_frames)
        except ERRORS as e:
            raise ToolError(str(e)) from None
        est = known_estimate(spec, num_frames)
        if est is not None:
            job["estimated_time"] = est["human"]
        return job

    @server.tool()
    def job_status(job_id: str | None = None) -> dict:
        """Progress of a generation job (images done/total, ETA, errors). Without job_id,
        returns the most recent jobs."""
        try:
            return jobs.status(job_id) if job_id else {"jobs": jobs.list()[:10]}
        except ERRORS as e:
            raise ToolError(str(e)) from None

    @server.tool()
    def cancel_job(job_id: str) -> dict:
        """Stop a running generation job. Images already rendered are kept; running the
        same spec again resumes where it stopped."""
        try:
            return jobs.cancel(job_id)
        except ERRORS as e:
            raise ToolError(str(e)) from None

    # -------------------------------------------------------------- review
    @server.tool()
    def dataset_summary(name: str, samples: int = 3) -> list:
        """Summarise a generated dataset: images, labels per class, object sizes in pixels
        (COCO small/medium/large), images without targets, and a few random labelled samples.
        name: a saved spec name (uses its output_dir) or a folder name under datasets/."""
        try:
            root = Path(ws.load_spec(name).output_dir) if name in ws.spec_names() else ws.dataset_dir(name)
        except ERRORS as e:
            raise ToolError(str(e)) from None
        if not (root / "annotations" / "coco.json").is_file():
            raise ToolError(f"no finished dataset named {name!r} (no annotations/coco.json)")
        coco = load_coco(root)
        areas = [a["area"] for a in coco["annotations"]]
        per_cam: dict[str, int] = {}
        for im in coco["images"]:
            per_cam[im["camera"]] = per_cam.get(im["camera"], 0) + 1
        per_cat = {n: 0 for n in coco["_names"].values()}
        for a in coco["annotations"]:
            per_cat[coco["_names"][a["category_id"]]] += 1
        summary = {
            "dataset": str(root), "images": len(coco["images"]), "images_per_camera": per_cam,
            "annotations": len(areas), "per_category": per_cat,
            "object_size_pixels": {
                "small(<32^2)": sum(a < 32**2 for a in areas),
                "medium": sum(32**2 <= a < 96**2 for a in areas),
                "large(>=96^2)": sum(a >= 96**2 for a in areas),
            },
            "images_without_targets": sum(1 for im in coco["images"] if im["id"] not in coco["_by_image"]),
            "files": {"coco": "annotations/coco.json", "yolo": "data.yaml + labels/",
                      "masks": "masks/instance, masks/semantic", "depth": "depth/ (mm)",
                      "poses": "annotations/frames.jsonl"},
        }
        picks = random.Random(0).sample(coco["images"], min(max(samples, 0), 6, len(coco["images"])))
        return [json.dumps(summary, indent=1)] + [Image(data=to_png(overlay(root, im, coco)), format="png") for im in picks]

    @server.tool()
    def list_devices() -> dict:
        """Report the render backend and which GPU/CPU it will use."""
        backend = get_backend("blender")
        st = backend.status()
        if not st.available:
            return {"blender": "not available", "detail": st.detail}
        try:
            return {"blender": st.detail, **backend.devices()}
        except BackendError as e:
            raise ToolError(str(e)) from None

    return server


def serve(workspace: str, read_dirs: list[str]) -> None:
    build_server(Workspace(workspace, read_dirs)).run()
