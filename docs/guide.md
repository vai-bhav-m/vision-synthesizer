# Synthesizer user guide

This guide is the full reference for Synthesizer: installation, the `synth` command line, the dataset spec, the output format, bringing your own assets, scaling up, and the internals. For using Synthesizer from an AI assistant, see [mcp.md](mcp.md). For related tools, see [prior-art.md](prior-art.md).

## Contents

1. [Installation](#installation)
2. [Command line](#command-line)
3. [Spec reference](#spec-reference)
4. [Output](#output)
5. [Using your own assets](#using-your-own-assets)
6. [Scaling up](#scaling-up)
7. [Architecture](#architecture)
8. [Adding a backend](#adding-a-backend)
9. [Licence](#licence)

## Installation

You need Python >= 3.10.

```bash
git clone <this repo> && cd Synthesizer
pip install -e .            # add [dev] for pytest
```

This installs the engine's dependencies, including `trimesh` (mesh loading), `mujoco` (drop physics) and `mcp` (the official MCP Python SDK, for `synth mcp`). If MuJoCo cannot be imported, `physics.mode: drop` falls back to non-overlapping placement (`place`) and prints a warning.

### Blender

Rendering needs Blender. Use either of these:

- **Blender program** (any recent install from blender.org). Put `blender` on your `PATH`, set `SYNTH_BLENDER=/path/to/blender`, or pass `--blender /path/to/blender` to `synth generate` or `synth devices`.
- **`bpy` from PyPI**: `pip install bpy`. Each bpy wheel supports exactly one Python version (for example 3.11), so check PyPI and create your environment with that version.

Synthesizer looks for Blender in this order: `--blender`, `SYNTH_BLENDER`, `blender` on `PATH`, then an importable `bpy` module. Either way, Blender runs in a separate process, so a Blender crash never takes down the caller.

### Check the setup

```bash
synth devices
# blender: available - /usr/bin/blender
#   version: 4.x
#   CPU: ...
#   GPU (OPTIX): NVIDIA GeForce ...
```

If no GPU is usable, it prints `GPU: none usable (rendering will use the CPU)`.

## Command line

| Command | Purpose |
|---|---|
| `synth init [TEMPLATE] [DEST]` | List the bundled templates, or copy one to `DEST` (default `<template>.yaml`). Refuses to overwrite an existing file. |
| `synth validate SPEC` | Check the spec and that every referenced file and folder exists and has usable files. |
| `synth preview SPEC [--frames N] [--out DIR]` | Render a few quick frames with labels drawn on, and print a rough time estimate. |
| `synth estimate SPEC [--frames N]` | Render one frame at full quality and estimate how long the whole run takes. |
| `synth generate SPEC [flags]` | Generate the dataset. |
| `synth finalize SPEC [--out DIR]` | (Re)build annotations from the rendered frames in the output folder. |
| `synth image-to-3d IMAGE [--mask M] [--size METRES] [--out OUT.glb] [--url URL]` | Turn a photo of one object into a mesh with your own image-to-3D server (see below). |
| `synth devices [--blender PATH]` | List backends and the CPUs/GPUs they can use. |
| `synth schema` | Print the full JSON schema of the spec, with every field, default and description. |
| `synth mcp [--workspace DIR] [--read-dir DIR]` | Run the MCP server over stdio for AI assistants. See [mcp.md](mcp.md). |

### Templates

The example specs ship with the package as templates (source: [`../src/synthesizer/templates/`](../src/synthesizer/templates/)):

- [`bin_picking`](../src/synthesizer/templates/bin_picking.yaml) uses only built-in shapes, so it needs no downloads.
- [`custom_mesh`](../src/synthesizer/templates/custom_mesh.yaml) shows a CAD part with a calibrated camera.

```bash
synth init                                   # list templates
synth init bin_picking                       # copy bin_picking.yaml into the current folder
synth validate bin_picking.yaml
synth preview bin_picking.yaml
synth generate bin_picking.yaml              # 4 frames x 2 cameras -> datasets/bin_picking_demo
synth generate bin_picking.yaml --frames 500 --samples 64 --out /data/bins
```

### preview

`synth preview` renders `--frames` frames (default 2) at reduced resolution (at most 480 px wide) and at most 16 samples, then saves copies with masks, boxes and class names drawn on in `<out>/overlays`. The default `<out>` is `previews/<name>` next to the spec. Use it to check objects, clutter, lighting and camera views before a long run. A preview always re-renders, so it never shows frames from an older version of the spec.

### Time estimates

`synth preview` ends with a rough estimate for the full run, scaled from the preview's smaller, noisier images. For a firmer number, `synth estimate spec.yaml` renders one frame from every camera at the spec's full resolution and samples, times it and extrapolates:

```
estimated time for 2000 frames (4000 images, 200 physics scenes): about 26 h (22 h to 30 h)
    render 93400s, physics/layout 140s, assets 11s; measured from a full-quality benchmark frame
```

The estimate counts the one-off asset preparation (convex decomposition), one physics run per scene, a cheap layout per extra view, renderer start-up, and per-image render time per camera. Render time is scaled by pixels × samples when the measurement used other settings. Estimates are for this machine and device: a GPU is often 10-50x faster than a CPU. If it is too slow, lower `render.samples` or resolution, or raise `randomization.views_per_scene`.

### generate

If a spec has no `output_dir`, the dataset goes to `datasets/<name>` next to the spec.

| Flag | Meaning |
|---|---|
| `--out DIR` | Override `output_dir` |
| `--frames N` | Override `num_frames` |
| `--start I`, `--count N` | Render only frames `I .. I+N-1` (see [Scaling up](#scaling-up)) |
| `--device auto\|cpu\|gpu` | Override `render.device` |
| `--samples N` | Override `render.samples` |
| `--blender PATH` | Blender executable |
| `--no-finalize` | Skip writing annotations (for parallel shards; run `synth finalize spec.yaml` afterwards) |
| `--events-json` | Print progress as JSON lines instead of text (used by the MCP job runner) |
| `-v`, `--verbose` | Show Blender's output |

Generation is resumable. If you run the same command again, it skips every frame whose images (and raw label data) already exist, then rebuilds the annotations.

With `--events-json`, each line is a JSON object with a `type` field, for example `backend`, `assets_ready`, `layout_done`, `render_start`, `image_done`, `finished_shard`, `finished`, or `error` with a `message`.

### assets

`synth assets fetch | status | path` manages the free CC0 starter pack of table textures and HDRIs; see [Textures and HDRIs](#textures-and-hdris).

### finalize

`synth finalize` rebuilds `annotations/coco.json`, `frames.jsonl`, `stats.json`, the masks, depth PNGs and YOLO labels from every frame present in the output folder (COCO and YOLO only if listed in `output.formats`). Pass `--out` if the frames were generated with `--out`.

## Spec reference

A spec is a YAML file. Relative paths resolve against the spec file's folder. Ranges can be written as `[min, max]` or as a single number, which gives a fixed value. Unknown keys are rejected. Run `synth schema` for every field, default and description.

| Section | Key fields |
|---|---|
| top level | `name`, `seed`, `num_frames` (every camera renders every frame), `output_dir` (default `datasets/<name>`), `backend` (default `blender`) |
| `objects[]` | Labelled objects. `name`, `category` (class label), `source` (`{primitive: box\|cylinder\|sphere\|cone\|capsule\|torus}` or `{file, up_axis, unit_scale}`), `count` [min,max] per frame, `size` (longest side in metres; omit to keep a file's size), `material` (`keep` \| `random` \| ranges: `hue`, `saturation`, `value`, `roughness`, `metallic` \| a list of these, one picked per instance) |
| `distractors` | Unlabelled clutter. `count`, `primitives`, `asset_dir` (+ `asset_up_axis`, `asset_unit_scale`), `size`, `aspect_jitter` |
| `workspace` | `type` (`table` \| `bin`), `spawn_area` (x, y metres), `bin` (`inner_size`, `wall_height`, `wall_thickness`), `surface` (`texture_dir` (a folder, or `"@starter"` for the free pack), `color_value`, `tile_size`, `roughness`) |
| `physics` | `mode` (`drop` = MuJoCo fall-and-settle \| `place` = no simulation), `settle_time_s`, `drop_height`, `collision` (`auto` \| `hull` \| `decompose`), `max_convex_parts` |
| `randomization` | `views_per_scene` (frames rendered from each physics scene), `per_view` (which of `lighting`, `environment`, `surface`, `materials` change every view; cameras always do) |
| `cameras[]` | Shared: `name`, `resolution`, `fov_deg` (horizontal), `intrinsics` (`fx fy cx cy`, overrides `fov_deg`; requires `resolution`). `type: fixed`: `position`, `look_at`, `position_jitter`, `look_at_jitter`, `roll_jitter_deg`. `type: wrist`: `distance`, `approach_cone_deg`, `target_jitter` |
| `lighting` | Area lights: `count`, `irradiance` (total W/m² at the workspace; light powers are derived from it), `distance`, `elevation_deg`, `size`, `temperature_k` |
| `environment` | `hdri_dir` (a folder, or `"@starter"`), `strength`, `color_value` (plain background when there is no HDRI) |
| `render` | `resolution` (default for cameras), `samples`, `denoise`, `device` (`auto` \| `cpu` \| `gpu`), `gpu_backend` (`auto` \| `OPTIX` \| `CUDA` \| `HIP` \| `ONEAPI` \| `METAL`), `sensor_noise` (Gaussian pixel noise std in 8-bit grey levels [min, max] per image, added after rendering; default 0) |
| `output` | `formats` (`coco`, `yolo`, `bop`; see [bop.md](bop.md)), `min_visible_pixels` (smaller instances get no annotation), `min_visible_objects` (the camera pose is resampled until this many targets are in view) |

Object names and camera names must be unique. A primitive object without `size` defaults to 0.05-0.1 m.

A wrist camera aims at a random labelled object from above, tilted at most `approach_cone_deg` from vertical, at a random `distance`.

### Randomization levels

A **scene** is one physics simulation: which objects appear and where they settle. A **view** is one rendering of a scene. Frame `f` is view `f % V` of scene `f // V`, where `V = randomization.views_per_scene`.

- Cameras are re-sampled for every view.
- Items listed in `per_view` (default `lighting` and `environment`) are re-sampled for every view too.
- Everything else (objects, poses, clutter, the surface, and materials unless listed) stays fixed for the scene.

```yaml
randomization:
  views_per_scene: 10        # 1 physics run, 10 different camera/lighting draws
  per_view: [lighting, environment, materials]
```

Use `views_per_scene: 1` (the default) for the most variety per image. Use 5-25 for BOP-style data or when physics is the bottleneck. Any frame can still be rendered on its own: scenes are seeded by `(seed, scene)` and views by `(seed, scene, view)`. For later views, if no camera pose meets `min_visible_objects`, the best attempt is kept rather than re-dropping the pile.

### Collision shapes

In `drop` mode, every object collides as its convex hull by default. A hull fills in holes and hollows: washers can't nest, cups can't stack, and L-brackets can't hook. Convex decomposition (CoACD) splits a concave mesh into several convex parts that do.

- `collision: auto` (default) decomposes meshes that are noticeably concave when CoACD is installed (`pip install coacd`, or `pip install -e ".[decompose]"`), otherwise uses hulls.
- `collision: decompose` always decomposes and errors if CoACD is missing.
- `collision: hull` never decomposes.

Decomposition takes a few seconds per mesh, once. Results are cached next to the prepared assets. Physics with parts takes about twice as long as with hulls.

### Coordinate conventions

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

## Using your own assets

`synth init custom_mesh` copies a template for a CAD part with a calibrated camera.

### Meshes

```yaml
objects:
  - name: bracket
    category: bracket
    source:
      file: assets/bracket.stl   # .glb .gltf .obj .stl .ply .off
      unit_scale: 0.001          # file units -> metres (mm: 0.001)
      up_axis: z                 # default: y for glTF/OBJ, z for STL/PLY/OFF
```

- Any format is converted once into a canonical glTF: metres, Z up, origin at the bounding-box centre. Results are cached in `<output>/_assets`.
- If you omit `size`, the real size is kept (correct for CAD parts). If you set it, the longest side is rescaled.
- `material: keep` uses the file's own materials and textures. `random` assigns a random colour, which is useful for STL.
- For parts that all share one material family, give ranges instead, so every instance gets a different shade of the right kind of material. Grey-white plastic:

  ```yaml
  material: {saturation: [0, 0.08], value: [0.55, 0.9], roughness: [0.3, 0.8]}
  ```

  `hue`, `saturation` and `value` are 0-1 (HSV). Unset fields cover the full range, non-metallic.
- A list mixes options: each instance picks one at random. Half random colours, half grey plastic:

  ```yaml
  material: [random, {saturation: [0, 0.08], value: [0.55, 0.9], roughness: [0.3, 0.8]}]
  ```

  In the T-LESS study, neither all-grey parts nor this mix gave a gain on every detector family, so use it to describe your parts, not as a realism setting.
- **Clutter meshes**: set `distractors.asset_dir` to a folder of meshes. All of them share `asset_up_axis` and `asset_unit_scale`.

### From a photo (image-to-3D)

SAM 3D Objects (Meta) and similar models turn one photo into a textured mesh. They need a large NVIDIA GPU (SAM 3D: 32 GB), so Synthesizer doesn't run them itself. It calls a server you host: a GPU box, a cloud VM, or a hosted endpoint wrapped in the same API. The contract is in [image-to-3d-api.md](image-to-3d-api.md). A reference server (with a mock engine for trying the flow without a GPU) is in [`../services/sam3d_server/`](../services/sam3d_server/).

```bash
export SYNTH_IMAGE_TO_3D_URL=http://gpu-box:8765     # and SYNTH_IMAGE_TO_3D_TOKEN if set
synth image-to-3d widget.png --size 0.08 --out assets/widget.glb   # PNG with transparency
synth image-to-3d photo.jpg --mask mask.png --size 0.08
```

- SAM 3D needs a mask of the object: either a transparent background or `--mask` (white = object).
- The model can't know real size, so pass `--size` (longest side in metres), or set `size` for the object in the spec.
- The result is a glTF (Y up): use it with `source: {file: assets/widget.glb}`.
- `<out>.glb.json` records the server, model, licence and inputs. SAM 3D's weights are under Meta's SAM licence, which you accept yourself when downloading them.

### Textures and HDRIs

Textured tables and HDRI lighting matter a lot for real-world accuracy. In our [T-LESS study](../experiments/tless/README.md) they raised the score of models trained on synthetic data alone by 8-21 box AP. Use them unless you have a reason not to.

**No texture library? Use the starter pack.** It is the free (CC0) set of 40 surface textures and 20 HDRIs used in that study, from [Poly Haven](https://polyhaven.com). Download it once (about 145 MB, into `~/.cache/synthesizer/starter`; set `SYNTH_STARTER_DIR` to change that):

```bash
synth assets fetch     # download what is missing; safe to re-run
synth assets status    # how many files are there
```

Then refer to it with the `@starter` keyword:

```yaml
workspace:
  surface: {texture_dir: "@starter"}
environment:
  hdri_dir: "@starter"
  strength: [0.3, 1.5]
```

Asset content powered by Poly Haven. The files are CC0, so datasets you render with them carry no licence conditions from the pack.

**Your own library:** point `workspace.surface.texture_dir` at a folder of images (`.png .jpg .jpeg .tif .tiff .exr .hdr`) and `environment.hdri_dir` at a folder of `.hdr`/`.exr` maps. Subfolders are searched too. Photos of your real cell's table, floor and walls are the best possible textures. Other CC0 sources: [ambientCG](https://ambientcg.com) for textures, Poly Haven for more HDRIs.

### Sensor noise

Renders are cleaner than camera images. `render.sensor_noise: [1, 3]` adds Gaussian noise with a standard deviation drawn per image from that range, in 8-bit grey levels, after rendering and denoising. Labels are unaffected. Industrial cameras are typically around 1-3.

In the T-LESS study, the settings that improved real-image accuracy for every model family we tried (YOLO11s-seg, Mask R-CNN with ResNet-50 and with a DINOv2 ViT) are textured tables with HDRI lighting, `render.sensor_noise: [1, 3]`, and dense piles: about 11 labelled parts per image (0-3 instances of each of 30 parts), many partly hidden. Together they raised box AP on the T-LESS test scenes by +8.1 (YOLO), +2.2 and +1.5 (Mask R-CNN) over textures alone, averaged over 3 seeds. Noise on its own helped only YOLO, so treat it as cheap insurance; density is the change that carries across models. Dimmer lighting, per-view re-texturing and many more distractors made things worse. Details: [experiments/tless/learnings.md](../experiments/tless/learnings.md), observations 14-18.

### Matching a real camera

Set `resolution` to the sensor's resolution and `intrinsics` to its calibrated `fx fy cx cy`. Lens distortion is not modelled, so compare the renders against undistorted images.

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

### GPU

With `render.device: auto`, Cycles uses the first available GPU backend (OptiX, CUDA, HIP, oneAPI or Metal) and every device of that backend. It falls back to CPU if none is found. With `device: gpu`, the run fails when no GPU is found, and `gpu_backend` forces a specific GPU API. Run `synth devices` to see what Blender detects. To pin a process to one NVIDIA GPU, use `CUDA_VISIBLE_DEVICES`, which Blender inherits.

### Sharding

Each frame is seeded by `(seed, frame index)`, so any range of frames can be rendered on its own and the result is the same as a single run. Split the frames across processes, GPUs or machines with `--start` and `--count`:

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

All sampling and physics run on the host. Every backend therefore renders the same scenes from the same spec, and backends stay small. The modules live in [`../src/synthesizer/`](../src/synthesizer/).

## Adding a backend

Implement `Backend` from [`src/synthesizer/backends/base.py`](../src/synthesizer/backends/base.py) and register it in `BACKENDS` in [`src/synthesizer/backends/__init__.py`](../src/synthesizer/backends/__init__.py). Users then select it with `backend: <name>` in the spec.

- `status()`: report whether the backend can run here.
- `devices()`: report the compute devices it can use.
- `render(job, on_event)`: for each `FrameTask` in the `RenderJob`, read the layout JSON, build the scene from the canonical `.glb` assets and, for every camera, write two files:
  - `image`: the RGB render as an 8-bit PNG
  - `raw`: an `.npz` with `ids` (HxW `uint16`, the layout `instance_id` at each pixel, 0 for background or unlabelled objects, no anti-aliasing) and `depth` (HxW `float32`, metres along the camera z axis, 0 for no hit)

  Report progress with `on_event({"type": "image_done", "frame": i, "camera": name, "seconds": s, "done": n, "total": m})`. The CLI reads all of these keys. Raise `BackendError` on failure.

Masks, COCO, YOLO and poses are all derived from these two files by the shared writers.

## Licence

Apache License 2.0, see [LICENSE](../LICENSE).

Blender itself is GPL-licensed. Synthesizer talks to it through its Python API, and Apache-2.0 is compatible with GPL-3.0, which current Blender versions use. Images and datasets you render are yours, whatever Synthesizer's or Blender's licence. Meshes, textures and HDRIs you bring keep their own licences.
