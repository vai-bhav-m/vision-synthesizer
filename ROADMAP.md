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
- [ ] Run the SAM 3D reference engine on a real GPU and fix whatever the untested `frame=camera` pose path needs
- [ ] Segmentation in the image-to-3D server (SAM 3 text/point prompts) so users needn't supply masks
- [ ] BOP: symmetries in models_info; faster amodal masks for dense meshes
- [ ] Shared asset cache across previews and datasets (decomposition runs once per mesh, not per folder)

## M3: built-in assistant (provider-neutral LLM layer, branch `features/m3`)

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
- [ ] CC0 textures for bins and tables; HDRI download helper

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

## Project

- [ ] GitHub Actions CI (fast tests; Blender tests on a schedule)
- [ ] PyPI release and a Docker image with Blender
- [ ] Multi-machine rendering helper (split frame ranges, then `synth finalize`)
