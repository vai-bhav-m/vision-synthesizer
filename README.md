# Synthesizer

Generate labelled synthetic training data for robot pick-and-place vision. Describe your parts, cameras and clutter in a short spec, or just chat with an AI assistant, and get physics-settled, path-traced images with pixel-perfect labels.

![Overhead and wrist camera views of a cluttered bin, with labels](docs/images/scene_0.jpg)
![Another scene](docs/images/scene_2.jpg)

Every image comes with instance masks, semantic masks, depth and 6D object poses:

![RGB, instance mask, semantic mask, depth](docs/images/modalities.jpg)

## What you get

- **Realistic piles:** objects fall into bins or onto tables with MuJoCo physics.
- **Robot cameras:** fixed workspace cameras and wrist cameras that approach objects from above. Give a real camera's intrinsics to match it.
- **Domain randomization:** clutter, materials, surfaces, HDRI backgrounds and lighting change every frame.
- **Labels:** COCO (boxes + instance masks), YOLO, semantic masks, depth, camera and object poses.
- **AI-native:** an MCP server lets Claude (and other MCP clients) inspect your meshes, write the spec, show labelled previews and run the job once you approve.
- **Scales:** uses NVIDIA/AMD/Intel/Apple GPUs when present, otherwise the CPU; runs are resumable and can be split across machines.

## Setup

```bash
pip install -e .            # Python 3.10+
pip install bpy             # or install Blender and put `blender` on PATH
synth devices               # check Blender and GPU
```

## Try it

```bash
synth init bin_picking                 # copy an example spec
synth preview bin_picking.yaml         # quick labelled preview
synth generate bin_picking.yaml        # full dataset in datasets/bin_picking_demo
```

## Use it from Claude

```bash
claude mcp add synthesizer -- $(which python) -m synthesizer.cli mcp --workspace ~/synth-workspace
```

Then ask, for example: *"Here's my bracket STL in ~/synth-workspace/assets. Make 2000 bin-picking images with an overhead and a wrist camera."*

## Docs

- [User guide](docs/guide.md): CLI, spec reference, outputs, your own meshes and cameras, scaling, architecture
- [MCP server](docs/mcp.md): setup for Claude Code / Desktop and other clients, tools, safety model
- [Prior art](docs/prior-art.md): related open-source projects and what we learned from them

Status: engine and MCP server working; image-to-3D assets, BOP export and more backends (Isaac Sim, Unreal) are next.

The showcase images are made by [scripts/make_showcase.py](scripts/make_showcase.py).

## License

[Apache-2.0](LICENSE)
