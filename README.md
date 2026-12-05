# Synthesizer

Generate labelled synthetic training data for robot pick-and-place vision. Describe your parts, cameras and clutter in a short spec, or just chat with an AI assistant, and get physics-settled, path-traced images with pixel-perfect labels.

![Overhead and wrist camera views of a cluttered bin, with labels](docs/images/scene_0.jpg)
![Another scene](docs/images/scene_2.jpg)

Every image comes with instance masks, semantic masks, depth and 6D object poses:

![RGB, instance mask, semantic mask, depth](docs/images/modalities.jpg)

## What you get

- **Realistic piles:** objects fall into bins or onto tables with MuJoCo physics; concave parts nest and tangle thanks to convex decomposition.
- **Robot cameras:** fixed workspace cameras and wrist cameras that approach objects from above. Give a real camera's intrinsics to match it.
- **Domain randomization:** clutter, materials, surfaces, HDRI backgrounds and lighting, per scene or per view.
- **Labels:** COCO (boxes + instance masks), YOLO, BOP (6D pose), semantic masks, depth, camera and object poses.
- **Photo to asset:** turn a photo into a mesh with SAM 3D running on your own GPU server.
- **Know before you run:** a time estimate for the full job from a preview or one benchmark frame.
- **AI-native:** chat with a built-in assistant (Claude, OpenAI or a local model) in the terminal or browser, or use the MCP server from Claude Desktop and other MCP clients. The AI inspects your meshes, writes the spec, shows labelled previews and runs the job once you approve.
- **Scales:** uses NVIDIA/AMD/Intel/Apple GPUs when present, otherwise the CPU; runs are resumable and can be split across machines.

## Setup

```bash
pip install -e ".[decompose]"   # Python 3.10+
pip install bpy             # or install Blender and put `blender` on PATH
synth devices               # check Blender and GPU
```

## Try it

```bash
synth init bin_picking                 # copy an example spec
synth assets fetch                     # optional: free CC0 textures + HDRIs (~145 MB)
synth preview bin_picking.yaml         # quick labelled preview
synth generate bin_picking.yaml        # full dataset in datasets/bin_picking_demo
```

## Chat with it

```bash
pip install -e ".[assistant]" && export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY, or a local model
synth ui          # chat in your browser; or `synth chat` in the terminal
```

## Use it from Claude Desktop / Claude Code

```bash
claude mcp add synthesizer -- $(which python) -m synthesizer.cli mcp --workspace ~/synth-workspace
```

Then ask, for example: *"Here's my bracket STL in ~/synth-workspace/assets. Make 2000 bin-picking images with an overhead and a wrist camera."*

## Docs

- [BOP output](docs/bop.md): 6D-pose datasets in BOP format
- [Image-to-3D API](docs/image-to-3d-api.md): the contract your SAM 3D server implements
- [User guide](docs/guide.md): CLI, spec reference, outputs, your own meshes and cameras, scaling, architecture
- [Built-in assistant](docs/assistant.md): `synth chat` / `synth ui`, providers, approval
- [MCP server](docs/mcp.md): setup for Claude Code / Desktop and other clients, tools, safety model
- [T-LESS study](experiments/tless/README.md): does Synthesizer data improve CNN/ViT detection on real images?
- [Prior art](docs/prior-art.md): related open-source projects and what we learned from them

Status and plans: see the [roadmap](ROADMAP.md).

The showcase images are made by [scripts/make_showcase.py](scripts/make_showcase.py).

## License

[Apache-2.0](LICENSE)
