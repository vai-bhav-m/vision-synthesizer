# Prior art: open-source synthetic CV data for pick-and-place

Compiled 2026-12-03 from GitHub READMEs, official docs and arXiv pages by a research agent. Claims marked **[unverified]** could not be confirmed from a primary source. Licences and maintenance status change; re-check before relying on them.

## 1. Procedural synthetic-data generators

**BlenderProc 2** - https://github.com/DLR-RM/BlenderProc
- **Licence and status:** GPL-3.0. Last tagged release v2.8.0 (Oct 2024, Blender 4.2); commits continued into 2026, so maintained but slow.
- **How it works:** a Python API running inside Blender Cycles (v1 used YAML configs; v2 dropped them). Outputs BOP, COCO (RLE), and HDF5 with depth, normals and segmentation.
- **Strengths:** the reference pipeline for BOP "PBR" training data.
- **Weaknesses for us:** Blender-only, GPL, no declarative spec, physics tied to Blender's Bullet, no LLM layer.
- **Its BOP recipe** (read for ideas only, never copy code):
  - Scene: 2x2 m room with random CC0 textures; targets plus distractors taken from other BOP datasets.
  - Placement: uniform SO(3) rotations, collision-free placement with up to 1000 tries.
  - Physics: 3-10 s simulation with high friction (100) and damping (0.99) so piles settle quickly.
  - Lighting: an emissive ceiling plus a point light on a shell.
  - Cameras: 25 per scene on a 0.61-1.24 m shell at 5-89 deg elevation, aimed at the object nearest the mean of 15 random targets, random roll, and a 0.3 m proximity check.
  - Output: chunks of 1000 images; bop_toolkit computes masks, visibility and COCO afterwards.

**Kubric** - https://github.com/google-research/kubric
- **Licence and status:** Apache-2.0. Pinned to Blender 2.93 and apparently dormant **[last commit unverified]**.
- **What it does:** PyBullet physics plus Blender rendering behind a neutral scene graph. Labels include segmentation, depth, optical flow and object coordinates.
- **Relevance:** the architecture closest to ours, and its licence lets us reuse code.

**NVIDIA Isaac Sim / Omniverse Replicator** - https://github.com/isaac-sim/IsaacSim
- **Licence and status:** Isaac Sim has been Apache-2.0 since 5.0. Kit and some `omni.*` extensions remain proprietary (`omni.replicator.core` licence **[unverified]**). 6.x is very active.
- **How it works:** Python graphs of randomizers bound to triggers (`on_frame`, `on_time`), with pluggable writers (COCO, KITTI, pose).
- **Strengths:** RTX rendering, sensor fidelity, PhysX/Newton physics.
- **Weaknesses:** heavy install, needs an RTX GPU, and the API changes between versions.
- **Isaac Lab:** BSD-3; for reinforcement learning, not datasets.

**Unity Perception / SynthDet**
- Discontinued by Unity.
- Still worth studying: its Randomizer / Tag / Parameter / Sampler abstraction and the SOLO label schema.

**NVISII** (Apache-2.0, OptiX)
- Used for NVIDIA's DOPE/HOPE datasets. Looks inactive.

**NDDS (UE4)** and **UnrealCV**
- Legacy tools; precedent for an Unreal backend.
- UnrealCV support for UE5 is **[unverified]**.

**Infinigen** (BSD-3) - https://github.com/princeton-vl/infinigen
- Procedural Blender scenes; the Indoors variant uses a constraint-solver layout language. Exports MJCF/URDF/USD.
- Useful to us as a source of backgrounds and as a model for its constraint DSL.

**NVIDIA scene_synthesizer** (Apache-2.0) - https://github.com/NVlabs/scene_synthesizer
- Procedural robot-manipulation scenes: placement on support surfaces and in containers, with collision checks. Exports USD/URDF/glTF.
- Very close to our layout stage, and its licence allows reuse.

**Newer work (2025-26)**
- SynthRender / I-AsSET: industrial guided domain randomization **[code unverified]**.
- SynTable: Isaac-based amodal tabletop data.
- Sceniris: fast batch collision checking **[licence unverified]**.

## 2. Bin-picking datasets and generators

- **XYZ-IBD** (2025): industrial bin-picking 6D benchmark. Its synthetic data uses the standard path: physics drop, then Cycles, then BOP.
- **BlenderBin**: drops parts into a bin with BlenderProc. Lesson: use convex decomposition (CoACD, V-HACD) for the parts *and* the bin to get stable piles, and run simulation separately from rendering.
- **waiyc/Bin-Picking-Dataset-Generation**: PyBullet + Open3D; outputs RGB-D, segmentation and point clouds.
- **MetaGraspNet**: bin-picking data with grasp labels and occlusion "layer" graphs (which object is safe to pick first) **[licence unverified]**.
- **SynPick**: PhysX pick sequences in BOP format.
- **ACRONYM** and **GraspNet-1Billion**: grasp-label datasets **[licences unverified]**.
- **Gap:** no generator offers grasp labels and CV labels together behind a neutral spec.

## 3. LLM- and MCP-driven 3D generation

**blender-mcp** - https://github.com/ahujasid/blender-mcp
- **Licence:** GPL-3.0 from v2.4.0; MIT up to v2.3.4.
- **Architecture:** a Blender add-on runs a localhost TCP server, with a separate MCP process in front of it.
- **Tools:** about 12 coarse ones: scene info; a "look" screenshot; arbitrary Python execution; asset search and import (Poly Haven, Sketchfab); and calls to 3D-generation services (Hunyuan3D, Rodin, Tripo, Meshy).
- **What to take from it:**
  - Coarse tools plus an image-returning "look" tool work well.
  - Its arbitrary code execution is remote code execution by design; the project later added a "safe mode".
  - Telemetry switched on by default drew criticism.
  - So: expose typed, spec-level tools only.

**Isaac Sim MCP servers**
- whats2000/isaacsim-mcp-server: MIT, about 41 tools, Isaac Sim 5.1-6.0.
- NVIDIA's official Isaac Sim MCP server retrieves documentation; it doesn't control the simulator.
- Lesson: pair control tools with knowledge resources.

**Research agents**
- SceneCraft: the LLM writes Blender code and a vision critic refines it.
- 3D-GPT: the LLM drives Infinigen parameters.
- LayoutGPT and Holodeck: the LLM produces layouts or constraints that a solver then places.
- Shared lesson: the LLM should output constraints or parameters, not coordinates or code. That is our spec design.

**"Text-to-dataset" tools** (Gen-n-Val, DatasetAgent, ...) are diffusion-based, not 3D. No open tool turns a conversation into a physics-settled, rendered, labelled 3D dataset; that niche appears open.

## 4. Assets

**CAD to mesh**
- Libraries: CadQuery/OCP, pythonocc, FreeCAD. All sit on OpenCASCADE (LGPL-2.1 + exception): depend on it via pip/conda, never vendor it.
- OCCT exports STEP to glTF natively. Expose tessellation tolerances in the spec.

**Image-to-3D models**

| Model | Licence | GPU memory | Output |
|---|---|---|---|
| TRELLIS.2 (Microsoft) | MIT; depends on nvdiffrast/nvdiffrec licences | ~24 GB (community builds ~8 GB) | PBR GLB |
| Hunyuan3D 2.x (Tencent) | Community licence; excludes EU/UK/South Korea; MAU cap | ~10-21 GB **[unverified]** | textured mesh |
| SAM 3D Objects (Meta) | Custom SAM licence | **[unverified]** | Gaussian splats; mesh export unclear |

Integrate these as optional plug-ins only, and record which model and licence produced each asset.

**Libraries**
- Poly Haven and ambientCG: CC0.
- Google Scanned Objects and YCB: CC-BY 4.0. A MuJoCo-ready GSO port exists.
- Objaverse: each object has its own CC licence, some non-commercial, so filter by licence.

## 5. Defect / anomaly generators

There is no mature open tool. Prior art:
- ScratchSim (2026): Bezier-curve scratches baked into UV maps **[code unverified]**.
- CrashCar101: dents via geometry nodes.
- Eyecandies: noise-texture defects.
- Schmedemann et al. (TUHH): defects with parameterised size and position.

Common pattern: build a parametric defect mask in UV space, use it to drive normals, displacement and roughness, and project it to the image for the label.

## Ideas worth adopting

1. **BOP writer:**
   - Files: `scene_camera.json`, `scene_gt.json` (mm), `scene_gt_info.json` (visible fraction), `mask/` + `mask_visib/`, `models_info.json` (diameter, symmetries).
   - Layout: 1000-image chunks, `_CAMTYPE` suffixes for multiple cameras.
   - Validate in CI with bop_toolkit (MIT).
2. **Camera sampling:** shell sampling with elevation limits, a point of interest from a random subset of targets, random roll, a proximity check, and minimum-visible-target checks.
3. **Physics settling:** high friction and damping while settling, periodic "still moving?" checks, convex decomposition of parts and bin, and renderer-independent settled poses.
4. **Randomizer levels:** say explicitly in the spec whether something changes per scene, per frame or per camera, so lighting and camera can be re-sampled without re-running physics.
5. **Materials:** randomise distractor PBR values, put CC0 textures on the bin and table, jitter light colour, and randomise HDRI rotation and strength.
6. **Distractor pack:** ship a default CC0/CC-BY distractor set (e.g. a GSO subset) with licence metadata.
7. **Layout constraints:** placement primitives such as "on surface", "in container" and "against wall".
8. **MCP design:**
   - Coarse typed tools; return images for self-critique.
   - Expose the schema and examples as resources.
   - No arbitrary code execution, bind to localhost, telemetry off.
   - A cost/time estimate before launching.
9. **Asset provenance:**
   - Keep a licence record per asset (SPDX id, source, author, NC flag).
   - Write it into COCO `licenses` and an ATTRIBUTION file.
   - Block NC assets for commercial use.
10. **Cheap extra labels:** visible fraction, amodal masks, occlusion order / pickable-first graph, NOCS maps.

## Where Synthesizer can differentiate

- A declarative, backend-neutral spec driven conversationally over MCP, with label-overlay previews.
- Physics that doesn't depend on the renderer: the same layouts can be rendered in Cycles, Isaac or Unreal for domain-gap studies.
- Robotics defaults: fixed and wrist cameras, bins, piles, BOP and YOLO, later grasp labels.
- An Apache-2.0 stack with licence-aware assets.
- Open pipelines nobody covers end to end: CAD to render, photo to 3D, procedural defects.

## Licence pitfalls

- **GPL, read for ideas only and never copy code:** BlenderProc; blender-mcp from v2.4.0.
- **Blender `bpy`:** keep the core importable without it. Only the worker runs inside Blender.
- **Compatible:** Infinigen (BSD-3); Kubric, NVISII, scene_synthesizer, Isaac Sim core (Apache-2.0); bop_toolkit (MIT **[verify]**).
- **Proprietary:**
  - Omniverse Kit extensions: optional install only.
  - Unreal Engine: covered by its EULA.
- **Model weights:** Hunyuan3D and SAM 3D have use restrictions; never make them default dependencies.
- **Assets:** CC-BY needs attribution in released datasets; Objaverse NC objects must be filtered out.
