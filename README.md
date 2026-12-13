# Synthesizer

**Labelled synthetic training data for robot pick-and-place vision.**

Give Synthesizer the 3D models of your parts. It drops them into realistic piles in a bin or on a table, renders what your robot's cameras would see, and labels every image automatically: boxes, instance masks, depth and 6D poses, with no hand labelling. It covers both camera setups used for picking: a **fixed camera** over the workspace and a **wrist camera** on the robot that looks at the pile from changing angles.

The easiest way to use it is to ask an AI assistant. Synthesizer is an MCP server, so Claude Desktop, Claude Code or any MCP client can look at your parts, set up the scene, show you labelled previews and generate the dataset once you approve.

**[Project page](https://vai-bhav-m.github.io/vision-synthesizer/)** · [User guide](docs/guide.md) · [MCP server](docs/mcp.md) · [T-LESS study](experiments/tless/README.md) · [Roadmap](ROADMAP.md)

![The same bin from a fixed camera and a wrist camera, each as a render and with its labels](docs/images/hero.jpg)

*One pile, two cameras. Every part gets a mask, a box and a class; the cube, sphere and capsule are distractors and get no label.*

## What you get

- **Labelled images, ready to train on.** COCO (boxes and instance masks), YOLO, BOP (6D pose), semantic masks, depth, camera and object poses. Labels come straight from the renderer, so they are pixel-exact.
- **Made for picking.** Physics-settled piles in bins or on tables, with the clutter, occlusion and distractors a robot actually sees. Fixed and wrist cameras, matched to your real camera's resolution and intrinsics.
- **Convenient.** Describe what you need in plain words to an AI assistant, or write a short YAML spec yourself. You see a labelled preview and a time estimate before anything long starts.
- **Shown to work.** On a real industrial benchmark, detectors trained on Synthesizer data beat ones trained on real images, on every model family we tried ([results below](#does-the-data-work-on-real-images)).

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

## Does the data work on real images?

We tested it on [T-LESS](https://bop.felk.cvut.cz/datasets/), an industrial benchmark of 30 texture-less, look-alike parts. Three detectors were trained with and without Synthesizer data, then scored on 6,552 real images from 13 scenes none of them saw in training (COCO box AP, %):

| Training data | YOLO11s-seg | Mask R-CNN ResNet-50 | Mask R-CNN DINOv2 ViT-S |
|---|---|---|---|
| 200 real images (no synthetic data) | 15.2 | 31.0 | 23.5 |
| **Synthesizer**, 10k images | **46.7** | **58.7** | **37.0** |
| **Synthesizer + 200 real** | **43.8** | **67.3** | **50.5** |
| *Reference:* BlenderProc, 10k images | 38.3 | 66.3 | 47.4 |
| *Reference:* BlenderProc + 200 real | 49.0 | 73.6 | 58.9 |

- **Synthetic data beats real data here.** 10,000 Synthesizer images beat 200 real ones by 14 to 32 points on every detector, with no real images at all. On top of 200 real images they add 27 to 36 points.
- **The gain holds across model families:** a one-stage CNN, a two-stage CNN and a vision transformer. So it comes from the data, not from one model's quirks.
- **BlenderProc**, the standard research renderer, is shown as a reference. Its T-LESS images were made by the BOP benchmark organisers specifically for these 30 parts. Synthesizer is ahead with YOLO and 6 to 10 points behind with both Mask R-CNN models. Closing that gap is on the [roadmap](ROADMAP.md).

Each Synthesizer run used 10,000 images from one short spec, with no tuning on the test scenes. Means of 3 training seeds; seed-to-seed spread is 0.3 to 2.6 points. Method, every arm and what did not help: [T-LESS study](experiments/tless/README.md).

## How much data do you need?

Box AP on the same real test images, means of 3 training seeds:

| Training data | YOLO11s-seg | Mask R-CNN R50 | Mask R-CNN ViT-S |
|---|---|---|---|
| 50 real | 13.1 | 25.6 | 15.2 |
| 200 real | 15.2 | 31.0 | 23.5 |
| 1k Synthesizer | 30.8 | 46.2 | 25.6 |
| 3k Synthesizer | 38.5 | 54.8 | 33.1 |
| 10k Synthesizer | 46.7 | 58.7 | 37.0 |
| 10k Synthesizer + 50 real | 40.8 | 66.5 | 46.9 |
| 10k Synthesizer + 200 real | 43.8 | 67.3 | 50.5 |

- **Start small.** 1,000 Synthesizer images, about 20 minutes of rendering, already beat 200 hand-labelled real images on every detector.
- **More keeps helping.** Going from 3k to 10k images still adds 4 to 8 points, so larger sets are worth trying.
- **A few real images go a long way.** With Mask R-CNN, 50 real images on top of synthetic data give most of the gain of 200.

## How long does it take?

On one desktop GPU, Synthesizer makes about **one image every 1.2 seconds**, including physics, rendering and labels, so 10,000 images take **under 4 hours**. Before the first image, it prepares each part's collision shapes once: 21 minutes for the 30 T-LESS parts. Without a GPU, expect about 7 seconds per image.

| | |
|---|---|
| GPU | NVIDIA RTX PRO 4000 Blackwell, 24 GB |
| CPU | Intel Core i7-13700, 16 cores; 32 GB RAM |
| Software | Ubuntu 22.04, Blender 5.0.1 (`bpy`), Cycles with OptiX |
| Per image | 720 × 540 pixels, 64 samples + denoising, about 11 parts and 3 to 10 distractors, 5 camera views per physics scene |
| Time | 1.2 s per image on the GPU, 7.2 s on the CPU alone; 21 min once to prepare 30 parts |
| Output | 7.7 GB per 10,000 images, with depth and masks |

Rendering runs on the GPU when there is one and falls back to the CPU. `synth estimate` predicts the time for your own spec on your own machine before you start.

## More features

![Eight scenes from one spec: textured tables, HDRI lighting, dense piles](docs/images/randomization.jpg)

- **Domain randomization.** Clutter density, distractor objects, part colours and materials, table textures, HDRI lighting and sensor noise, re-sampled per scene or per camera view.
- **Realistic piles.** MuJoCo physics, with convex decomposition so hollow and concave parts nest and tangle.
- **Photo to 3D asset.** No mesh? Turn a photo of the part into one with SAM 3D, on your own GPU server.
- **Scales.** NVIDIA, AMD, Intel or Apple GPUs, CPU fallback. Runs resume after a stop and can be split across machines.

![Dense piles on textured tables, rendered and labelled](docs/images/labels.jpg)

## Limitations

- **Tested on one benchmark so far.** T-LESS has matte, texture-less plastic parts. Shiny metal, transparent and very thin parts are untested.
- **Behind BlenderProc on Mask R-CNN.** On T-LESS, BlenderProc's purpose-made images still score 6 to 10 points higher with both Mask R-CNN models.
- **Rigid parts only.** No cables, bags, cloth or other deformable objects.
- **You need a 3D mesh of each part** as STL, OBJ, PLY or glTF. STEP and IGES import is planned. Photo-to-3D needs your own GPU server, and its upstream model asks for 32 GB of VRAM or more.
- **Simple camera model.** A pinhole camera with your intrinsics and pixel noise. No lens distortion or motion blur yet, so compare against undistorted images.
- **How you mix in real images matters.** With YOLO, real images mixed in at about 20% of training samples (50 or 200 of them) scored lower than synthetic images alone. Both Mask R-CNN models gained.
- **Tested on Linux with an NVIDIA GPU.** Blender supports AMD, Intel and Apple GPUs and the CPU, and Synthesizer uses them, but we have not benchmarked them.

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

The randomized and labelled sample images show the T-LESS CAD models (CC BY 4.0; Hodaň et al., WACV 2017) on CC0 textures and HDRIs from [Poly Haven](https://polyhaven.com). The bin scenes use simple machined parts generated by [scripts/make_showcase.py](scripts/make_showcase.py).
