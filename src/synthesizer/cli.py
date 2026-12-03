"""Command line: ``synth validate | generate | devices | schema``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from .backends import BACKENDS, BackendError, get_backend
from .spec import check_files, json_schema, load_spec


def _load(path: str):
    try:
        spec = load_spec(path)
    except ValidationError as e:
        sys.exit(f"Invalid spec {path}:\n{e}")
    except FileNotFoundError:
        sys.exit(f"Spec not found: {path}")
    problems = check_files(spec)
    if problems:
        sys.exit("Spec problems:\n  " + "\n  ".join(problems))
    return spec


def cmd_validate(args) -> None:
    spec = _load(args.spec)
    cams = ", ".join(f"{c.name} ({c.type})" for c in spec.cameras)
    print(f"OK: '{spec.name}': {spec.num_frames} frames x {len(spec.cameras)} cameras [{cams}]")
    print(f"    categories: {', '.join(spec.categories())}; output: {spec.output_dir}")


def cmd_generate(args) -> None:
    spec = _load(args.spec)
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
        sys.exit(f"error: {e}")
    print(f"dataset: {spec.output_dir}")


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
    g.add_argument("-v", "--verbose", action="store_true", help="show Blender's output")
    g.set_defaults(func=cmd_generate)

    f = sub.add_parser("finalize", help="(re)build annotations from rendered outputs")
    f.add_argument("spec")
    f.add_argument("--out", help="output folder (overrides output_dir)")
    f.set_defaults(func=cmd_finalize)

    d = sub.add_parser("devices", help="list backends and GPUs/CPUs they can use")
    d.add_argument("--blender", help="path to the blender executable")
    d.set_defaults(func=cmd_devices)

    s = sub.add_parser("schema", help="print the spec JSON schema")
    s.set_defaults(func=cmd_schema)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
