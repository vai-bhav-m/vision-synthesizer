# Roadmap

Living to-do list for Synthesizer. Tick items as they land; add new ideas under the milestone they belong to.

## Done

- [x] **M0: engine.** Spec, assets, MuJoCo drop physics, Blender backend (GPU with CPU fallback), COCO/YOLO/masks/depth/poses, resumable and shardable runs.
- [x] **M1: MCP server.** Workspace sandbox, labelled previews, approval gate, background jobs, dataset summaries.

## M2: data quality and assets (branch `features/m2`)

- [x] Spec settings for BOP, randomization levels and collision shapes
- [x] BOP writer, validated with bop_toolkit
- [x] Randomization levels: simulate once per scene, render several views (cameras, lights and looks re-sampled per view)
- [x] Convex decomposition (CoACD) so hollow and concave parts stack and nest in bins
- [x] Time estimate before launching a job (CLI and MCP)
- [x] Image-to-3D via a user-hosted SAM 3D server: API contract, reference server, client, CLI command, MCP tool
- [ ] Push the branch to GitHub once the repo has a remote
- [x] Check the `frame=camera` pose math against upstream code (fixed: non-unit quaternions) and unit-test it
- [x] Blender rendering verified on an NVIDIA GPU (OptiX, RTX PRO 4000 Blackwell): ~4x faster than CPU, estimate within 3%
- [x] Render ~3.5x faster per image (GPU denoising, persistent data, ID pass via shader AOVs instead of a material override; labels bit-identical)
- [ ] Run the SAM 3D reference engine end to end on a GPU (needs gated weights; upstream asks for >= 32 GB VRAM and a cu121 stack without Blackwell kernels)
- [ ] Segmentation in the image-to-3D server (SAM 3 text/point prompts) so users needn't supply masks
- [ ] BOP: symmetries in models_info; faster amodal masks for dense meshes
- [ ] Shared asset cache across previews and datasets (decomposition runs once per mesh, not per folder)

## M3: built-in assistant (provider-neutral LLM layer, branch `features/m3`)

Written on `features/m3` but left out of the v0.1 release until it has been tested with a real model. Ticked items exist on that branch only.

- [x] `synth chat`: a small agent loop that uses the same tools as the MCP server, with an app-level approval prompt
- [x] Provider adapters: Anthropic, OpenAI, and OpenAI-compatible local servers (Ollama, vLLM)
- [ ] Vision self-check: the agent looks at preview overlays and fixes the spec (bad exposure, objects out of view)
- [x] `synth ui`: local web page on top of the same agent
- [ ] Try the assistant end to end with a real Anthropic key (so far tested with a scripted model only)
- [ ] Streaming replies (text appears as it is written)
- [ ] Resume a saved chat session

## M4: more simulators

- [ ] Isaac Sim / Replicator backend that renders the same layouts
- [ ] Unreal backend
- [ ] Cross-backend domain-gap study on identical layouts

## Assets

- [ ] CAD import (STEP/IGES via OpenCASCADE), with tessellation tolerance in the spec
- [ ] Photo textures applied to CAD parts
- [ ] Other image-to-3D providers behind the same API (TRELLIS, Hunyuan3D)
- [x] CC0 table textures and HDRI download helper (starter pack)
- [ ] Sensor blur / motion blur option

## Labels

- [ ] Amodal masks and visible fraction in COCO extras
- [ ] Occlusion order / "pickable first" graph for bin picking
- [ ] Keypoints, NOCS maps
- [ ] Grasp labels (parallel-jaw and suction)
- [ ] Procedural defects for anomaly detection

## Scenes and cameras

- [ ] Shell camera sampling (elevation limits, random roll, proximity check)
- [ ] Layout constraints: on surface, in container, against wall
- [ ] Physics: high friction/damping while settling; stability check before rendering

## Evaluation

- [x] T-LESS study ([experiments/tless](experiments/tless/README.md)): Synthesizer vs real vs BlenderProc for YOLO11-seg, Mask R-CNN R50 and DINOv2 ViT-S (one seed)
- [x] Generator ablations on the real validation split: clutter density (+3.1 AP), sensor noise (+2.7), lighting level and part material range (no gain) ([ablation.md](experiments/tless/ablation.md))
- [x] Combine dense + noise (+5.2 AP together); denser than `[0, 2]` gives no further gain
- [x] Confirm the tuned spec on the test scenes: YOLO 37.1 → 47.5 (synthetic only), Mask R-CNN roughly unchanged
- [x] Screen generator ablations with Mask R-CNN R50 as well as YOLO; 3 seeds on the test scenes
- [x] Baseline spec that gains on every model family (`dense3`: YOLO +8.1, R50 +2.2, ViT-S +1.5 over textures alone)
- [ ] Repeat real-only and real + `dense3` with 3 seeds per model (bar already met on 1 seed: +29 / +38 / +27 AP) (the bar is a consistent gain over no synthetic data, not beating BlenderProc)
- [ ] Later, not a blocker: close the Mask R-CNN gap to BlenderProc (8-10 AP): room walls, real-object distractors, unstable part poses
- [x] Material lists: mix material families per instance
- [x] Make textured surfaces and HDRIs easy defaults: `synth assets fetch` + `"@starter"` (CC0, Poly Haven)
- [x] Repeat headline synthetic-only arms with 3 seeds
- [ ] Same protocol on a customer part with a small labelled real set
- [ ] 6D pose evaluation (BOP toolkit)

## Project

- [ ] GitHub Actions CI (fast tests; Blender tests on a schedule)
- [ ] PyPI release and a Docker image with Blender
- [ ] Multi-machine rendering helper (split frame ranges, then `synth finalize`)
