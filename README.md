# Synthesizer

**Labelled synthetic training data for robot pick-and-place vision.**

Give Synthesizer the 3D models of your parts. It drops them into realistic piles in a bin or on a table, renders what your robot's cameras would see, and labels every image automatically: boxes, instance masks, depth and 6D poses, with no hand labelling. It covers both camera setups used for picking: a **fixed camera** over the workspace and a **wrist camera** on the robot that looks at the pile from changing angles.

The easiest way to use it is to ask an AI assistant. Synthesizer is an MCP server, so Claude Desktop, Claude Code or any MCP client can look at your parts, set up the scene, show you labelled previews and generate the dataset once you approve.

**[Project page](https://vai-bhav-m.github.io/vision-synthesizer/)** · [User guide](docs/guide.md) · [MCP server](docs/mcp.md) · [Results](experiments/README.md) · [Roadmap](ROADMAP.md)

![The same bin from a fixed camera and a wrist camera, each as a render and with its labels](docs/images/hero.jpg)

*One pile, two cameras. Every part gets a mask, a box and a class; the cube, sphere and capsule are distractors and get no label.*

## What you get

- **Labelled images, ready to train on.** COCO (boxes and instance masks), YOLO, BOP (6D pose), semantic masks, depth, camera and object poses. Labels come straight from the renderer, so they are pixel-exact.
- **Made for picking.** Physics-settled piles in bins or on tables, with the clutter, occlusion and distractors a robot actually sees. Fixed and wrist cameras, matched to your real camera's resolution and intrinsics.
- **Convenient.** Describe what you need in plain words to an AI assistant, or write a short YAML spec yourself. You see a labelled preview and a time estimate before anything long starts.
- **Shown to work.** On a real industrial benchmark, detectors trained on Synthesizer data beat ones trained on real images, on every model family we tried ([results](experiments/README.md)).

![RGB, instance mask, semantic mask and depth for the fixed camera view](docs/images/modalities.jpg)

## Installation

You need Python 3.10 or newer and Blender, either as the `bpy` package or as the program.

```bash
git clone https://github.com/vai-bhav-m/vision-synthesizer.git
cd vision-synthesizer
pip install -e ".[decompose]"
pip install bpy        # or install Blender from blender.org and put `blender` on PATH
synth devices          # check that Blender and your GPU are found
synth assets fetch     # optional: free CC0 table textures and HDRI lighting (~145 MB)
```

Each `bpy` wheel supports exactly one Python version (for example 3.11), so create your environment with that version.

## Use it from an AI assistant

Register the MCP server with Claude Code (for Claude Desktop and other clients, see [docs/mcp.md](docs/mcp.md)):

```bash
claude mcp add synthesizer -- $(which python) -m synthesizer.cli mcp --workspace ~/synth-workspace
```

Put your part meshes (STL, OBJ, PLY or glTF) in `~/synth-workspace/assets` and ask, for example:

> *"Here's my bracket STL. Make 2000 bin-picking images with an overhead camera and a wrist camera, about ten brackets per bin."*

The assistant then:

1. checks your meshes' size, units and orientation, and asks you if anything is unclear;
2. writes the spec: parts, bin or table, clutter, cameras;
3. renders a few labelled previews and shows them to you, with an estimate of the full run time;
4. starts the full dataset only after you approve, and summarises it when it finishes.

The server only writes inside the workspace folder. It refuses a full run unless that exact spec was previewed first and the assistant passes on your approval.

## Or from the command line

```bash
synth init bin_picking               # copy an example spec
synth preview bin_picking.yaml       # quick labelled preview
synth generate bin_picking.yaml      # the full dataset, in datasets/bin_picking_demo
```

A spec is a short YAML file: your parts and how many of each, the bin or table, the cameras and what to randomize. The [user guide](docs/guide.md) has the full reference.

## Shown to work on real images

We tested Synthesizer on [T-LESS](https://bop.felk.cvut.cz/datasets/), a real industrial benchmark of 30 look-alike parts. Three detectors were trained with and without Synthesizer data and scored on 6,552 real images they never saw:

- **+27 to 36 points of box AP** when Synthesizer images are added to 200 real ones, on a one-stage CNN, a two-stage CNN and a vision transformer.
- **1,000 Synthesizer images**, about 20 minutes of rendering, already beat 200 hand-labelled real images.
- **About 1.2 seconds per labelled image** on one desktop GPU: 10,000 images in under 4 hours.

Tables, data needs, timing, hardware and limitations: **[results](experiments/README.md)**.

## More features

![Eight scenes from one spec: textured tables, HDRI lighting, dense piles](docs/images/randomization.jpg)

- **Domain randomization.** Clutter density, distractor objects, part colours and materials, table textures, HDRI lighting and sensor noise, re-sampled per scene or per camera view.
- **Realistic piles.** MuJoCo physics, with convex decomposition so hollow and concave parts nest and tangle.
- **Photo to 3D asset.** No mesh? Turn a photo of the part into one with SAM 3D, on your own GPU server.
- **Scales.** NVIDIA, AMD, Intel or Apple GPUs, CPU fallback. Runs resume after a stop and can be split across machines.

![Dense piles on textured tables, rendered and labelled](docs/images/labels.jpg)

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
- [Results](experiments/README.md): accuracy on real images, data needs, generation time, limitations
- [T-LESS study](experiments/tless/README.md): the full method, every training run and what did not help
- [Prior art](docs/prior-art.md): related open-source projects and what we learned from them

## Credits and licence

Synthesizer is released under [Apache-2.0](LICENSE).

The randomized and labelled sample images show the T-LESS CAD models (CC BY 4.0; Hodaň et al., WACV 2017) on CC0 textures and HDRIs from [Poly Haven](https://polyhaven.com). The bin scenes use simple machined parts generated by [scripts/make_showcase.py](scripts/make_showcase.py).
