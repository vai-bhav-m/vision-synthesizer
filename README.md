# Synthesizer

Labelled synthetic training images for robot pick-and-place vision.

You describe your parts, cameras and clutter in a short spec. Synthesizer drops the parts into piles with real physics and renders them with Blender's path tracer. Every image comes with pixel-perfect labels: boxes, instance masks, depth and 6D poses. You can drive it from the command line, or let an AI assistant such as Claude write the spec and run the job for you.

**[Project page](https://vai-bhav-m.github.io/vision-synthesizer/)** · [User guide](docs/guide.md) · [T-LESS study](experiments/tless/README.md) · [Roadmap](ROADMAP.md)

![Eight randomized scenes: textured tables, HDRI lighting, dense piles](docs/images/randomization.jpg)

## Does it help on real images?

We tested it on [T-LESS](https://bop.felk.cvut.cz/datasets/), a hard industrial benchmark of 30 texture-less parts. Three detectors were trained on Synthesizer data, then scored on 6,552 real images from 13 scenes they never saw (box AP):

| Detector | 200 real images only | Synthesizer only | Synthesizer + 200 real |
|---|---|---|---|
| YOLO11s-seg | 14.1 | 46.7 | 43.0 |
| Mask R-CNN, ResNet-50 | 30.0 | 58.7 | 67.6 |
| Mask R-CNN, DINOv2 ViT-S | 23.4 | 37.0 | 50.3 |

Synthesizer data gives a large gain on every model family, a CNN detector, a CNN two-stage model and a vision-transformer one. That points to the data itself, not one model's quirks. The "Synthesizer only" column averages 3 seeds; the other two columns are one seed each for now. Full method, all results and what did and didn't help: [T-LESS study](experiments/tless/README.md).

## Features

![Labelled dense piles: RGB on the left, instance masks and boxes on the right](docs/images/labels.jpg)

- **Realistic piles.** Parts fall into bins or onto tables with MuJoCo physics. Hollow and concave parts nest and tangle thanks to convex decomposition (CoACD).
- **Robot cameras.** Fixed workspace cameras, and wrist cameras that approach the pile from above. Give a real camera's intrinsics to match it.
- **Domain randomization.** Clutter density, distractor objects, part materials and colours, table textures, HDRI lighting and sensor noise, re-sampled per scene or per view. A free CC0 starter pack of textures and HDRIs is one command away.
- **Labels.** COCO (boxes and instance masks), YOLO, BOP (6D pose, checked with the official toolkit), semantic masks, depth, camera and object poses.

  ![RGB, instance mask, semantic mask and depth for one bin scene](docs/images/modalities.jpg)

- **Know before you run.** A labelled preview and a time estimate for the full job, before anything long starts.
- **Use it from an AI assistant.** An MCP server lets Claude Desktop, Claude Code or any MCP client look at your meshes, write the spec, show you labelled previews and start the job once you approve.
- **Photo to 3D asset.** Turn a photo of a part into a mesh with SAM 3D, running on your own GPU server.
- **Scales.** Uses NVIDIA, AMD, Intel or Apple GPUs when present, otherwise the CPU. Runs resume after a stop and can be split across machines.

![Overhead and wrist camera views of the same bin, raw and labelled](docs/images/scene_0.jpg)

## Installation

You need Python 3.10 or newer and Blender, either as a program or as the `bpy` package.

```bash
git clone https://github.com/vai-bhav-m/vision-synthesizer.git
cd vision-synthesizer
pip install -e ".[decompose]"
```

Then add Blender in one of two ways:

- **`bpy` from PyPI:** `pip install bpy`. Each bpy wheel supports exactly one Python version (for example 3.11), so create your environment with that version.
- **Blender program:** install it from [blender.org](https://www.blender.org/download/) and put `blender` on your `PATH`, or set `SYNTH_BLENDER=/path/to/blender`.

Check that Blender and your GPU are found:

```bash
synth devices
```

## Quick start

```bash
synth init bin_picking               # copy an example spec
synth assets fetch                   # optional: free CC0 textures and HDRIs (~145 MB)
synth preview bin_picking.yaml       # quick labelled preview
synth generate bin_picking.yaml      # the full dataset, in datasets/bin_picking_demo
```

To use your own parts, point the spec at your meshes (STL, OBJ, PLY or glTF). The [user guide](docs/guide.md) covers the spec, your own cameras and scaling up.

### From Claude Desktop or Claude Code

```bash
claude mcp add synthesizer -- $(which python) -m synthesizer.cli mcp --workspace ~/synth-workspace
```

Then ask, for example: *"Here's my bracket STL in ~/synth-workspace/assets. Make 2000 bin-picking images with an overhead and a wrist camera."* See [docs/mcp.md](docs/mcp.md) for other clients and the safety model.

## Upcoming

- **Built-in assistant:** `synth chat` in the terminal and `synth ui` in the browser, with Claude, OpenAI or a local model. Written, being tested.
- **More simulators:** Isaac Sim / Replicator and Unreal backends that render the same layouts.
- **CAD import:** STEP and IGES files directly, with photo textures on CAD parts.
- **More labels:** amodal masks, occlusion order for bin picking, grasp labels, keypoints.
- **Defects:** procedural scratches and dents for anomaly detection.
- **Remote MCP:** an HTTP transport for web-based assistants.
- **Customer-part validation:** the T-LESS protocol repeated on a real customer part.

The full list is in the [roadmap](ROADMAP.md).

## Docs

- [User guide](docs/guide.md): command line, spec reference, outputs, your own assets and cameras, scaling, architecture
- [MCP server](docs/mcp.md): setup for Claude Desktop, Claude Code and other clients; tools; safety model
- [BOP output](docs/bop.md): 6D-pose datasets in BOP format
- [Image-to-3D API](docs/image-to-3d-api.md): the contract your SAM 3D server implements
- [T-LESS study](experiments/tless/README.md): does Synthesizer data improve detection on real images?
- [Prior art](docs/prior-art.md): related open-source projects and what we learned from them

## Credits and licence

Synthesizer is released under [Apache-2.0](LICENSE).

The randomized and labelled sample images show the T-LESS CAD models (CC BY 4.0; Hodaň et al., WACV 2017) on CC0 textures and HDRIs from [Poly Haven](https://polyhaven.com). The bin scenes use parts generated by [scripts/make_showcase.py](scripts/make_showcase.py).
