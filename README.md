# Synthesizer

Synthesizer generates labelled synthetic computer-vision datasets for robot pick-and-place: fixed workspace cameras and wrist cameras looking at cluttered tables and bins. You describe the dataset in a YAML spec (objects, clutter, workspace, cameras, lighting, labels). The engine normalises your meshes, drops them into the scene with physics and renders every frame. It writes COCO, YOLO, instance/semantic masks, depth, and full 6D poses with camera intrinsics.

**Status: milestone 1.** The engine and the `synth` CLI work, with Blender Cycles as the render backend. An MCP server lets an AI assistant design, preview and generate datasets for you (local stdio transport: Claude Code, Claude Desktop, Cursor, VS Code, ...). Planned:

- an HTTP transport for the MCP server, so remote clients such as ChatGPT can connect (next)
- an asset pipeline that builds meshes from CAD files and photos
- a built-in agent that does not depend on one model provider
- Isaac Sim and Unreal render backends
- BOP-format export

## Install

You need Python >= 3.10.

```bash
git clone <this repo> && cd Synthesizer
pip install -e .            # add [dev] for pytest
```

This installs the engine's dependencies, including `trimesh` (mesh loading), `mujoco` (drop physics) and `mcp` (the official MCP Python SDK, for `synth mcp`). If MuJoCo cannot be imported, `physics.mode: drop` falls back to non-overlapping placement and prints a warning.

Rendering needs Blender. Use either of these:

- **Blender program** (any recent install from blender.org). Put `blender` on your `PATH`, set `SYNTH_BLENDER=/path/to/blender`, or pass `--blender /path/to/blender`.
- **`bpy` from PyPI**: `pip install bpy`. Each bpy wheel supports exactly one Python version (for example 3.11), so check PyPI and create your environment with that version.

Either way, Blender runs in a separate process, so a Blender crash never takes down the caller.

Check the setup:

```bash
synth devices
# blender: available - /usr/bin/blender
#   version: 4.x
#   CPU: ...
#   GPU (OPTIX): NVIDIA GeForce ...
```

## Quickstart

The example specs ship with the package as templates. `bin_picking` uses only built-in shapes, so it needs no downloads.

```bash
synth init                                   # list templates (bin_picking, custom_mesh)
synth init bin_picking                       # copy bin_picking.yaml into the current folder
synth validate bin_picking.yaml              # check the spec and referenced files
synth preview bin_picking.yaml               # 2 quick low-res frames with labels drawn on
synth generate bin_picking.yaml              # 4 frames x 2 cameras -> datasets/bin_picking_demo
synth generate bin_picking.yaml --frames 500 --samples 64 --out /data/bins
```

If a spec has no `output_dir`, the dataset goes to `datasets/<name>` next to the spec.

`synth preview spec.yaml [--frames N] [--out DIR]` renders a few frames at reduced resolution (at most 480 px wide) and 16 samples, then saves copies with masks, boxes and class names drawn on in `<out>/overlays`. The default `<out>` is `previews/<name>` next to the spec. Use it to check objects, clutter, lighting and camera views before a long run.

Useful `generate` flags:

| Flag | Meaning |
|---|---|
| `--out DIR` | Override `output_dir` |
| `--frames N` | Override `num_frames` |
| `--start I`, `--count N` | Render only frames `I .. I+N-1` (see [Scaling up](#scaling-up)) |
| `--device auto\|cpu\|gpu` | Override `render.device` |
| `--samples N` | Override `render.samples` |
| `--blender PATH` | Blender executable |
| `--no-finalize` | Skip writing annotations (for parallel shards, then run `synth finalize spec.yaml`) |
| `--events-json` | Print progress as JSON lines (used by the MCP job runner) |
| `-v` | Show Blender's output |

Generation is resumable. If you run the same command again, it skips every frame whose images already exist.

## Use it from an AI assistant (MCP)

`synth mcp` runs a local MCP server over stdio. The assistant can inspect your meshes, write specs, render previews and, once you approve a preview, run the full generation as a background job. It writes only inside one workspace folder.

To set it up in Claude Code:

1. Find the Python of the environment where Synthesizer is installed: `which python` (with that environment active).
2. Register the server: `claude mcp add synthesizer -- /path/to/python -m synthesizer.cli mcp --workspace ~/synth-workspace`
3. Start `claude` and ask for a dataset, for example "make a bin-picking dataset of M6 nuts seen by a wrist camera".

See [docs/mcp.md](docs/mcp.md) for Claude Desktop and other clients, the tool reference, the safety model and troubleshooting.

## Spec reference

Relative paths in a spec resolve against the spec file's folder. Ranges can be written as `[min, max]` or as a single number, which gives a fixed value. Run `synth schema` to print the full JSON schema with every field, default and description.

| Section | Key fields |
|---|---|
| top level | `name`, `seed`, `num_frames` (scenes; every camera renders every scene), `output_dir` (default `datasets/<name>`), `backend` (default `blender`) |
| `objects[]` | Labelled objects. `name`, `category` (class label), `source` (`{primitive: box\|cylinder\|sphere\|cone\|capsule\|torus}` or `{file, up_axis, unit_scale}`), `count` [min,max] per frame, `size` (longest side in metres; omit to keep a file's size), `material` (`keep` \| `random`) |
| `distractors` | Unlabelled clutter. `count`, `primitives`, `asset_dir` (+ `asset_up_axis`, `asset_unit_scale`), `size`, `aspect_jitter` |
| `workspace` | `type` (`table` \| `bin`), `spawn_area` (x, y metres), `bin` (`inner_size`, `wall_height`, `wall_thickness`), `surface` (`texture_dir`, `color_value`, `tile_size`, `roughness`) |
| `physics` | `mode` (`drop` = MuJoCo fall-and-settle \| `place` = no simulation), `settle_time_s`, `drop_height` |
| `cameras[]` | Shared: `name`, `resolution`, `fov_deg` (horizontal), `intrinsics` (`fx fy cx cy`, overrides `fov_deg`). `type: fixed`: `position`, `look_at`, `position_jitter`, `look_at_jitter`, `roll_jitter_deg`. `type: wrist`: `distance`, `approach_cone_deg`, `target_jitter` |
| `lighting` | Area lights: `count`, `irradiance` (total W/m² at the workspace; light powers are derived from it), `distance`, `elevation_deg`, `size`, `temperature_k` |
| `environment` | `hdri_dir`, `strength`, `color_value` (plain background when there is no HDRI) |
| `render` | `resolution` (default for cameras), `samples`, `denoise`, `device` (`auto` \| `cpu` \| `gpu`), `gpu_backend` (`auto` \| `OPTIX` \| `CUDA` \| `HIP` \| `ONEAPI` \| `METAL`) |
| `output` | `formats` (`coco`, `yolo`), `min_visible_pixels` (smaller instances get no annotation), `min_visible_objects` (the camera pose is resampled until this many targets are in view) |

A wrist camera aims at a random labelled object from above, tilted at most `approach_cone_deg` from vertical, at a random `distance`.

**Coordinate conventions**

- World: right-handed, **Z up, metres**. The workspace surface (table top or bin floor) is at **z = 0**, centred on the origin.
- Camera poses (`cam2world`) and object poses (`obj2cam`) are 4x4 matrices in the **OpenCV camera convention**: x right, y down, z forward.
- An object's frame is its canonical asset frame: metres, Z up, origin at the centre of the bounding box.

## Output

```
datasets/<name>/
  images/000012_overhead.png          RGB, 8-bit
  masks/instance/000012_overhead.png  uint16, pixel = instance id (0 = none)
  masks/semantic/000012_overhead.png  uint8 (uint16 if >255 classes), pixel = category id (0 = background)
  depth/000012_overhead.png           uint16, millimetres along the camera z axis (0 = no hit)
  labels/000012_overhead.txt          YOLO boxes
  data.yaml                           YOLO dataset file
  annotations/coco.json               COCO boxes + uncompressed RLE instance masks
  annotations/frames.jsonl            one line per image: K, cam2world, objects with obj2cam
  annotations/stats.json              counts per category, empty images
  spec.yaml                           the exact spec used
  _assets/ _layouts/ _raw/            caches and intermediate files (needed for resuming)
```

Image names are `<frame:06d>_<camera>`.

- **COCO**: category ids are 1..N in the order categories first appear in `objects`. Each image entry also carries `frame` and `camera`.
- **YOLO**: class ids are 0..N-1 in the same order. `data.yaml` points `train` and `val` at `images/`, so split the dataset yourself.
- **frames.jsonl**: `file_name`, `frame`, `camera`, `width`, `height`, `K` (3x3), `cam2world` (4x4). It also has `objects[]` with `instance_id`, `category`, `category_id`, `bbox` [x, y, w, h], `area`, `asset`, `scale` (per-axis scale applied to the canonical asset) and `obj2cam` (4x4). Only objects that pass `min_visible_pixels` are listed.
- **Depth**: a pixel value of 1000 means 1 m along the optical axis, not along the ray. Divide by 1000 to get metres.

## Using your own meshes

`synth init custom_mesh` copies a template for a CAD part with a calibrated camera.

```yaml
objects:
  - name: bracket
    category: bracket
    source:
      file: assets/bracket.stl   # .glb .gltf .obj .stl .ply .off
      unit_scale: 0.001          # file units -> metres (mm: 0.001)
      up_axis: z                 # default: y for glTF/OBJ, z for STL/PLY/OFF
```

- When you load a file, any format is converted once into a canonical glTF: metres, Z up, origin at the bounding-box centre. Results are cached in `<output>/_assets`.
- If you omit `size`, the real size is kept (correct for CAD parts). If you set it, the longest side is rescaled.
- `material: keep` uses the file's own materials and textures. `random` assigns a random colour, which is useful for STL.
- **Clutter meshes**: set `distractors.asset_dir` to a folder of meshes. All of them share `asset_up_axis` and `asset_unit_scale`.
- **Textures and HDRIs**: point `workspace.surface.texture_dir` at a folder of images (`.png .jpg .tif .exr .hdr`) and `environment.hdri_dir` at a folder of `.hdr`/`.exr` maps. Subfolders are searched too. Poly Haven (CC0) is a good source for both.
- **Match a real camera**: set `resolution` to the sensor's resolution and `intrinsics` to its calibrated `fx fy cx cy`. Lens distortion is not modelled, so compare the renders against undistorted images.

```yaml
cameras:
  - name: cell_cam
    type: fixed
    resolution: [1280, 720]
    intrinsics: {fx: 910, fy: 910, cx: 640, cy: 360}
    position: [0.0, -0.5, 0.7]
    look_at: [0.0, 0.0, 0.0]
```

## Scaling up

**GPU.** With `render.device: auto`, Cycles uses the first available GPU backend (OptiX, CUDA, HIP, oneAPI or Metal) and every device of that backend. It falls back to CPU if none is found. With `device: gpu`, the run fails when no GPU is found, and `gpu_backend` forces a specific GPU API. Run `synth devices` to see what Blender detects. To pin a process to one NVIDIA GPU, use `CUDA_VISIBLE_DEVICES`, which Blender inherits.

**Sharding.** Each frame is seeded by `(seed, frame index)`, so any range of frames can be rendered on its own and the result is the same as a single run. Split the frames across processes, GPUs or machines with `--start` and `--count`:

```bash
# two GPUs on one machine, same output folder
CUDA_VISIBLE_DEVICES=0 synth generate spec.yaml --frames 10000 --start 0    --count 5000 --no-finalize &
CUDA_VISIBLE_DEVICES=1 synth generate spec.yaml --frames 10000 --start 5000 --count 5000 --no-finalize &
wait
synth finalize spec.yaml                     # builds annotations for all rendered frames
```

A run without `--no-finalize` rebuilds the annotation files from all frames present in the output folder. When shards run in parallel, skip that step in each shard and run `synth finalize` once at the end (pass `--out` if the shards used `--out`), so `coco.json`, YOLO labels and `frames.jsonl` cover every frame. For several machines, render the shards separately, merge the output folders (including `_layouts/`), then finalize once.

## Architecture

```
 spec.yaml ──► DatasetSpec (pydantic, backend-neutral)
                   │
                   ▼
           assets.py  any mesh / primitive ──► canonical .glb (metres, Z up) + hull
                   │
                   ▼
           layout.py  per frame, seeded by (seed, index):
                      objects + clutter ──► physics.py (MuJoCo drop) ──► poses
                      materials, lights, environment, camera K + cam2world
                      ──► _layouts/000012.json
                   │
                   ▼
           backend    renders exactly that scene, makes no random choices
           (Blender Cycles; Isaac Sim, Unreal planned)
                      ──► images/*.png + _raw/*.npz (ids, depth)
                   │
                   ▼
           writers/   masks, depth PNG, COCO, YOLO, frames.jsonl, stats
```

All sampling and physics run on the host. Every backend therefore renders the same scenes from the same spec, and backends stay small.

### Adding a backend

Implement `Backend` from `src/synthesizer/backends/base.py` and register it in `BACKENDS` in `src/synthesizer/backends/__init__.py`. Users then select it with `backend: <name>` in the spec.

- `status()`: report whether the backend can run here.
- `devices()`: report the compute devices it can use.
- `render(job, on_event)`: for each `FrameTask` in the `RenderJob`, read the layout JSON, build the scene from the canonical `.glb` assets and, for every camera, write two files:
  - `image`: the RGB render as an 8-bit PNG
  - `raw`: an `.npz` with `ids` (HxW `uint16`, the layout `instance_id` at each pixel, 0 for background or unlabelled objects, no anti-aliasing) and `depth` (HxW `float32`, metres along the camera z axis, 0 for no hit)

  Report progress with `on_event({"type": "image_done", "frame": i, "camera": name, "seconds": s, "done": n, "total": m})`. The CLI reads all of these keys. Raise `BackendError` on failure.

Masks, COCO, YOLO and poses are all derived from these two files by the shared writers.

## License

Apache License 2.0, see [LICENSE](LICENSE).

Blender itself is GPL-licensed. Synthesizer talks to it through its Python API, and Apache-2.0 is compatible with GPL-3.0, which current Blender versions use. Images and datasets you render are yours, whatever Synthesizer's or Blender's licence. Meshes, textures and HDRIs you bring keep their own licences.
