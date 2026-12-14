# Results: does Synthesizer data work on real images?

This page sums up how well detectors trained on Synthesizer data do on real photos, how much data you need, how long it takes to make, and what we have not shown yet. It is also on the [project page](https://vai-bhav-m.github.io/vision-synthesizer/experiments/). The full method, every training run and what did not help are in the [T-LESS study](tless/README.md).

**[Project README](../README.md)** · [Project page](https://vai-bhav-m.github.io/vision-synthesizer/) · [T-LESS study](tless/README.md) · [All results](tless/results.md)

## The test

[T-LESS](https://bop.felk.cvut.cz/datasets/) is an industrial benchmark of 30 texture-less parts that look alike, which is hard for any detector. We trained three detectors with and without Synthesizer data, then scored them on 6,552 real images from 13 scenes none of them saw in training:

- **YOLO11s-seg**, a one-stage CNN
- **Mask R-CNN with a ResNet-50 backbone**, a two-stage CNN
- **Mask R-CNN with a DINOv2 ViT-S backbone**, a vision transformer

Every number is COCO box AP (%), the mean of 3 training seeds. The Synthesizer images come from one short spec, with no tuning on the test scenes.

## With and without Synthesizer data

| Training data | YOLO11s-seg | Mask R-CNN R50 | Mask R-CNN ViT-S |
|---|---|---|---|
| 200 real images (no synthetic data) | 15.2 | 31.0 | 23.5 |
| **Synthesizer**, 10k images | **46.7** | **58.7** | **37.0** |
| **Synthesizer + 200 real** | **43.8** | **67.3** | **50.5** |
| *Reference:* BlenderProc, 10k images | 38.3 | 66.3 | 47.4 |
| *Reference:* BlenderProc + 200 real | 49.0 | 73.6 | 58.9 |

- **Synthetic data beats real data here.** 10,000 Synthesizer images beat 200 real ones by 14 to 32 points on every detector, with no real images at all. Added to 200 real images, they gain 27 to 36 points.
- **The gain holds across model families:** a one-stage CNN, a two-stage CNN and a vision transformer. So it comes from the data, not from one model's quirks.
- **It is not noise.** Training runs with different seeds differ by 0.3 to 2.6 points, far less than the gains.
- **BlenderProc**, the standard research renderer, is shown as a reference. Its T-LESS images were made by the BOP benchmark organisers specifically for these 30 parts. Synthesizer is ahead with YOLO and 6 to 10 points behind with both Mask R-CNN models.

## How much data do you need?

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

`synth estimate` predicts the time for your own spec on your own machine before you start.

## Limitations

What we have not shown yet, so you can judge whether it fits your parts.

- **Tested on one benchmark so far.** T-LESS has matte, texture-less plastic parts. Shiny metal, transparent and very thin parts are untested.
- **Behind BlenderProc on Mask R-CNN.** On T-LESS, BlenderProc's purpose-made images still score 6 to 10 points higher with both Mask R-CNN models.
- **Rigid parts only.** No cables, bags, cloth or other deformable objects.
- **You need a 3D mesh of each part** as STL, OBJ, PLY or glTF. STEP and IGES import is planned. Photo-to-3D needs your own GPU server, and its upstream model asks for 32 GB of VRAM or more.
- **Simple camera model.** A pinhole camera with your intrinsics and pixel noise. No lens distortion or motion blur yet, so compare against undistorted images.
- **How you mix in real images matters.** With YOLO, real images mixed in at about 20% of training samples (50 or 200 of them) scored lower than synthetic images alone. Both Mask R-CNN models gained.
- **Tested on Linux with an NVIDIA GPU.** Blender supports AMD, Intel and Apple GPUs and the CPU, and Synthesizer uses them, but we have not benchmarked them.

## Reproduce it

Every spec, training script and result file is in [tless/](tless/README.md), with the commands to rebuild the sets, train each model and regenerate the tables.
