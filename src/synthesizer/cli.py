"""Command line: ``synth init | validate | preview | estimate | generate | finalize | assets | image-to-3d | chat | ui | devices | schema | mcp``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from .backends import BACKENDS, BackendError, get_backend
from .spec import check_files, json_schema, load_spec


def _fail(message: str, events_json: bool = False):
    if events_json:
        print(json.dumps({"type": "error", "message": message}), flush=True)
    sys.exit(message)


def _load(path: str, events_json: bool = False):
    try:
        spec = load_spec(path)
    except ValidationError as e:
        _fail(f"Invalid spec {path}:\n{e}", events_json)
    except FileNotFoundError:
        _fail(f"Spec not found: {path}", events_json)
    problems = check_files(spec)
    if problems:
        _fail("Spec problems:\n  " + "\n  ".join(problems), events_json)
    return spec


def cmd_validate(args) -> None:
    spec = _load(args.spec)
    cams = ", ".join(f"{c.name} ({c.type})" for c in spec.cameras)
    print(f"OK: '{spec.name}': {spec.num_frames} frames x {len(spec.cameras)} cameras [{cams}]")
    print(f"    categories: {', '.join(spec.categories())}; output: {spec.output_dir}")


def cmd_generate(args) -> None:
    spec = _load(args.spec, args.events_json)
    if args.out:
        spec.output_dir = Path(args.out).resolve()
    if args.frames:
        spec.num_frames = args.frames
    if args.device:
        spec.render.device = args.device
    if args.samples:
        spec.render.samples = args.samples
    t0 = time.time()

    def on_event(e: dict) -> None:
        if args.events_json:  # machine-readable progress for the MCP job runner
            print(json.dumps(e), flush=True)
            return
        kind = e.get("type")
        if kind == "backend":
            print(f"backend: {e['name']} ({e['detail']})")
        elif kind == "device":
            gpu = f" {e.get('backend')} {e.get('names')}" if e["device"] == "GPU" else ""
            print(f"render device: {e['device']}{gpu} (Blender {e.get('blender')})")
        elif kind == "render_start":
            print(f"rendering {e['images']} images ({e['frames']} frames)...")
        elif kind == "image_done":
            n = f"[{e['done']}/{e['total']}] " if "done" in e and "total" in e else ""
            print(f"  {n}frame {e['frame']} {e['camera']}: {e.get('seconds', '?')}s", flush=True)
        elif kind == "finished_shard":
            print(f"rendered {e['frames']} frames; run `synth finalize` after all shards finish")
        elif kind == "finished":
            print(f"done in {time.time() - t0:.0f}s: {e['images']} images, {e['annotations']} annotations "
                  f"{e['per_category']}, {e['empty_images']} images without targets")

    try:
        from .pipeline import generate

        generate(
            spec,
            start=args.start,
            count=args.count,
            backend_options={"executable": args.blender, "verbose": args.verbose},
            on_event=on_event,
            finalize_output=not args.no_finalize,
        )
    except (BackendError, RuntimeError) as e:
        if args.events_json:
            print(json.dumps({"type": "error", "message": str(e)}), flush=True)
        sys.exit(f"error: {e}")
    if not args.events_json:
        print(f"dataset: {spec.output_dir}")


def cmd_init(args) -> None:
    from importlib.resources import files

    names = sorted(p.name[:-5] for p in files("synthesizer.templates").iterdir() if p.name.endswith(".yaml"))
    if not args.template:
        print("templates: " + ", ".join(names))
        return
    if args.template not in names:
        sys.exit(f"unknown template {args.template!r}; available: {', '.join(names)}")
    dest = Path(args.dest or f"{args.template}.yaml")
    if dest.exists():
        sys.exit(f"{dest} already exists")
    dest.write_text(files("synthesizer.templates").joinpath(f"{args.template}.yaml").read_text())
    print(f"wrote {dest}")


def cmd_preview(args) -> None:
    spec = _load(args.spec)
    from .preview import render_preview

    out = Path(args.out or Path(args.spec).resolve().parent / "previews" / spec.name).resolve()
    images, stats = render_preview(spec, out, frames=args.frames)
    sheet = out / "overlays"
    sheet.mkdir(exist_ok=True)
    for name, img in images:
        img.save(sheet / name)
    print(f"{len(images)} preview images with labels in {sheet}  ({stats['annotations']} annotations)")
    _print_estimate(stats["estimate"], hint=True)


def _print_estimate(est: dict, hint: bool = False) -> None:
    b = est["breakdown_s"]
    print(f"estimated time for {est['frames']} frames ({est['images']} images, {est['scenes']} physics scenes): "
          f"{est['human']}")
    print(f"    render {b['render']:.0f}s, physics/layout {b['layout_physics']:.0f}s, assets {b['assets']:.0f}s; "
          f"{est['basis']}")
    if hint:
        print("    run `synth estimate` for a measured figure (renders one full-quality frame)")


def cmd_estimate(args) -> None:
    spec = _load(args.spec)
    if args.frames:
        spec.num_frames = args.frames
    from .estimate import benchmark

    out = Path(Path(args.spec).resolve().parent / "previews" / f"{spec.name}_benchmark").resolve()
    print("rendering one frame at full quality to time it...", flush=True)
    _, est = benchmark(spec, out)
    _print_estimate(est)


def cmd_image_to_3d(args) -> None:
    from .image_to_3d import ImageTo3DError, image_to_3d, rescale_glb

    out = Path(args.out or Path(args.image).with_suffix(".glb"))
    options = {"seed": args.seed} if args.seed is not None else {}
    last = [-1]

    def progress(frac: float, message: str) -> None:
        pct = int(frac * 100)
        if pct != last[0]:
            last[0] = pct
            print(f"  {pct:3d}% {message}", flush=True)

    try:
        meta = image_to_3d(args.image, out, mask=args.mask, options=options, url=args.url,
                           timeout_s=args.timeout, on_progress=progress)
        if args.size:
            meta = {**meta, **rescale_glb(out, args.size)}
    except (ImageTo3DError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    print(f"wrote {out} (model: {meta.get('model')}; provenance in {out.name}.json)")
    if not meta.get("scale_known"):
        print("size unknown: pass --size METRES, or set `size` for this object in your spec")


def _assistant(args):
    """Workspace + provider for `synth chat` / `synth ui`."""
    from .agent.providers import make_provider
    from .agent.types import ProviderError
    from .workspace import Workspace

    ws = Workspace(Path(args.workspace).expanduser(), [Path(d).expanduser() for d in args.read_dir or []])
    try:
        provider = make_provider(args.provider, args.model, args.base_url)
    except ProviderError as e:
        sys.exit(f"error: {e}")
    return ws, provider


def cmd_chat(args) -> None:
    import asyncio

    from .agent.terminal import TerminalUI, chat

    ws, provider = _assistant(args)
    try:
        asyncio.run(chat(provider, ws, TerminalUI(open_images=args.open_images), args.message))
    except KeyboardInterrupt:
        print()


def cmd_ui(args) -> None:
    from .agent.web import serve_ui

    ws, provider = _assistant(args)
    try:
        serve_ui(provider, ws, host="127.0.0.1", port=args.port, open_browser=not args.no_browser,
                 ready=lambda url: print(f"Synthesizer assistant at {url}  (Ctrl+C to stop)", flush=True))
    except KeyboardInterrupt:
        print()


def cmd_mcp(args) -> None:
    from .mcp_server import serve

    serve(args.workspace, args.read_dir or [])


def cmd_finalize(args) -> None:
    spec = _load(args.spec)
    if args.out:
        spec.output_dir = Path(args.out).resolve()
    from .writers import finalize

    stats = finalize(spec, Path(spec.output_dir))
    (Path(spec.output_dir) / "annotations" / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{stats['images']} images, {stats['annotations']} annotations {stats['per_category']}")


def cmd_devices(args) -> None:
    for name, cls in BACKENDS.items():
        backend = get_backend(name, executable=args.blender) if name == "blender" else cls()
        st = backend.status()
        print(f"{name}: {'available' if st.available else 'not available'} - {st.detail}")
        if st.available:
            try:
                d = backend.devices()
            except BackendError as e:
                print(f"  could not query devices: {e}")
                continue
            print(f"  version: {d.get('blender', '?')}")
            print(f"  CPU: {', '.join(d.get('cpu', [])) or '?'}")
            gpus = d.get("gpu") or {}
            if gpus:
                for kind, names in gpus.items():
                    print(f"  GPU ({kind}): {', '.join(names)}")
            else:
                print("  GPU: none usable (rendering will use the CPU)")


def cmd_assets(args) -> None:
    from . import starter_pack as sp

    if args.action == "path":
        print(f"textures: {sp.textures_dir()}\nhdris:    {sp.hdris_dir()}")
        return
    missing = sp.missing()
    total = len(sp.plan())
    if args.action == "status":
        print(f"starter pack: {total - len(missing)}/{total} files in {sp.cache_dir()}")
        if missing:
            print("run `synth assets fetch` to download the rest (~145 MB, CC0, from Poly Haven)")
        return
    if not missing:
        print(f"starter pack already complete in {sp.cache_dir()}")
    else:
        print(f"downloading {len(missing)} files (~145 MB for the full pack) to {sp.cache_dir()}")
        try:
            sp.fetch()
        except Exception as e:  # network errors: report, keep what was fetched
            sys.exit(f"download stopped: {e}\nrun `synth assets fetch` again to resume")
    print(sp.CREDIT)
    print('use it in a spec with  workspace.surface.texture_dir: "@starter"  and  environment.hdri_dir: "@starter"')


def cmd_schema(args) -> None:
    print(json.dumps(json_schema(), indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="synth", description="Synthetic computer-vision datasets.")
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="check a spec file")
    v.add_argument("spec")
    v.set_defaults(func=cmd_validate)

    g = sub.add_parser("generate", help="generate a dataset from a spec")
    g.add_argument("spec")
    g.add_argument("--out", help="output folder (overrides output_dir)")
    g.add_argument("--frames", type=int, help="override num_frames")
    g.add_argument("--start", type=int, default=0, help="first frame index to render")
    g.add_argument("--count", type=int, help="render at most this many frames from --start")
    g.add_argument("--device", choices=["auto", "cpu", "gpu"], help="override render.device")
    g.add_argument("--samples", type=int, help="override render.samples")
    g.add_argument("--blender", help="path to the blender executable")
    g.add_argument("--no-finalize", action="store_true",
                   help="skip writing annotations (for parallel shards; run `synth finalize` after)")
    g.add_argument("--events-json", action="store_true", help="print progress as JSON lines")
    g.add_argument("-v", "--verbose", action="store_true", help="show Blender's output")
    g.set_defaults(func=cmd_generate)

    f = sub.add_parser("finalize", help="(re)build annotations from rendered outputs")
    f.add_argument("spec")
    f.add_argument("--out", help="output folder (overrides output_dir)")
    f.set_defaults(func=cmd_finalize)

    d = sub.add_parser("devices", help="list backends and GPUs/CPUs they can use")
    d.add_argument("--blender", help="path to the blender executable")
    d.set_defaults(func=cmd_devices)

    i = sub.add_parser("init", help="copy a template spec (no name: list templates)")
    i.add_argument("template", nargs="?")
    i.add_argument("dest", nargs="?", help="where to write it (default: <template>.yaml)")
    i.set_defaults(func=cmd_init)

    pv = sub.add_parser("preview", help="render a few low-quality frames with labels drawn on")
    pv.add_argument("spec")
    pv.add_argument("--frames", type=int, default=2)
    pv.add_argument("--out", help="preview folder (default: previews/<name> next to the spec)")
    pv.set_defaults(func=cmd_preview)

    e = sub.add_parser("estimate", help="time one full-quality frame and estimate the whole run")
    e.add_argument("spec")
    e.add_argument("--frames", type=int, help="estimate for this many frames instead of num_frames")
    e.set_defaults(func=cmd_estimate)

    it = sub.add_parser("image-to-3d", help="turn a photo into a mesh via your image-to-3D (SAM 3D) server")
    it.add_argument("image", help="photo of one object (PNG with transparency, or give --mask)")
    it.add_argument("--mask", help="PNG mask, white = the object")
    it.add_argument("--out", help="output .glb (default: next to the image)")
    it.add_argument("--size", type=float, help="real longest side in metres (the model can't know it)")
    it.add_argument("--seed", type=int)
    it.add_argument("--url", help="server URL (default: $SYNTH_IMAGE_TO_3D_URL); token from $SYNTH_IMAGE_TO_3D_TOKEN")
    it.add_argument("--timeout", type=float, default=1800.0, help="seconds to wait for the job")
    it.set_defaults(func=cmd_image_to_3d)

    def assistant_args(a) -> None:
        a.add_argument("--provider", choices=["anthropic", "openai", "local"],
                       help="LLM provider (default: anthropic if ANTHROPIC_API_KEY is set, else openai if "
                            "OPENAI_API_KEY is set)")
        a.add_argument("--model", help="model id (default for anthropic: claude-opus-5-5)")
        a.add_argument("--base-url", help="OpenAI-compatible server for --provider local, "
                                          "e.g. http://localhost:11434/v1 (Ollama)")
        a.add_argument("--workspace", default=os.environ.get("SYNTH_WORKSPACE", "~/synth-workspace"),
                       help="folder the assistant may write to (default: $SYNTH_WORKSPACE or ~/synth-workspace)")
        a.add_argument("--read-dir", action="append", help="extra read-only folder for assets (repeatable)")

    c = sub.add_parser("chat", help="chat with the built-in assistant in the terminal")
    assistant_args(c)
    c.add_argument("--open-images", action="store_true", help="open preview images in the system viewer")
    c.add_argument("message", nargs="?", help="first message (optional)")
    c.set_defaults(func=cmd_chat)

    u = sub.add_parser("ui", help="chat with the built-in assistant in a local web page")
    assistant_args(u)
    u.add_argument("--port", type=int, default=0, help="port (default: a free one)")
    u.add_argument("--no-browser", action="store_true", help="don't open the browser")
    u.set_defaults(func=cmd_ui)

    m = sub.add_parser("mcp", help="run the MCP server (stdio) for AI assistants")
    m.add_argument("--workspace", default=os.environ.get("SYNTH_WORKSPACE", "~/synth-workspace"),
                   help="folder the AI may write to (default: $SYNTH_WORKSPACE or ~/synth-workspace)")
    m.add_argument("--read-dir", action="append",
                   help="extra read-only folder for assets (repeatable)")
    m.set_defaults(func=cmd_mcp)

    a = sub.add_parser("assets", help="free CC0 starter pack of table textures and HDRIs (Poly Haven)")
    a.add_argument("action", choices=["fetch", "status", "path"],
                   help="fetch = download what is missing; status = what is there; path = where it lives")
    a.set_defaults(func=cmd_assets)

    s = sub.add_parser("schema", help="print the spec JSON schema")
    s.set_defaults(func=cmd_schema)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
