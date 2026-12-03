# Image-to-3D server API (v1)

Synthesizer can turn a photo of an object into a 3D mesh asset, but it never
runs the reconstruction model itself — most users have no suitable GPU.
Instead, **you host a small HTTP server** next to the model (a local GPU box,
a cloud VM, a lab cluster node…) and Synthesizer talks to it with this API.

* Reference server: [`services/sam3d_server/server.py`](../services/sam3d_server/server.py)
  (stdlib-only; engines `mock` and `sam3d`). See its [README](../services/sam3d_server/README.md).
* Client: `synthesizer.image_to_3d` (stdlib `urllib`).
* The contract is model-agnostic. It was designed from the actual inference
  code of **SAM 3D Objects** (facebookresearch/sam-3d-objects, read at commit
  [`f91db411c50efee93d8db7aeb323885650f6f722`](https://github.com/facebookresearch/sam-3d-objects/tree/f91db411c50efee93d8db7aeb323885650f6f722),
  2026-06-02), and fits TRELLIS, Hunyuan3D, etc. equally well. File paths
  below refer to that commit.

## 1. What SAM 3D Objects actually needs and produces

| | Upstream fact | Source |
|---|---|---|
| Entry point | `Inference(config_path, compile=False)` then `output = inference(image, mask, seed=42)` | `demo.py`, `notebook/inference.py:83-122` |
| Image | RGB `uint8` HxWx3 numpy array (any size; extra channels dropped) | `inference.py:94-99` (`merge_mask_to_rgba`) |
| Mask | **Required.** Boolean HxW, same size as the image; packed into the alpha channel. Upstream masks are PNGs loaded as `> 0` (last channel if RGB(A)) | `inference.py:94-99`, `load_mask` (`inference.py:351`) |
| How masks are made | Not by SAM 3D. The demo images ship pre-computed masks (`notebook/images/*/N.png`); in practice they come from SAM / SAM 3 / any segmenter. Hosted services (e.g. fal's `fal-ai/sam-3/3d-objects`) chain SAM 3 for text/point/box prompts | `notebook/images/`, `README.md` |
| Seed | `seed: int | None` → `torch.manual_seed` | `inference_pipeline_pointmap.py:385-420` |
| Other knobs (`Inference.__call__` hard-codes them) | `with_mesh_postprocess=False`, `with_texture_baking=False`, `with_layout_postprocess=False`, `use_vertex_color=True`, `stage1_inference_steps=None`, `stage2_inference_steps` (pipeline default 25/25) | `inference.py:109-121`, `inference_pipeline.py:83-89` |
| Optional pointmap | HxWx3 float tensor in PyTorch3D camera convention; otherwise MoGe predicts one from the image | `inference_pipeline_pointmap.py:262-317` |
| Output dict | `"gs"` Gaussian splat (`.save_ply()`), `"glb"` `trimesh.Trimesh` or `None`, `"rotation"` (quaternion **w,x,y,z**), `"translation"`, `"scale"` (isotropic, 3 equal values), `"pointmap"`, … | `inference_pipeline.py:536-569`, `inference_utils.py:562-566`, `inference_pipeline_pointmap.py:504-509` |
| Mesh | Built by `to_glb`: raw marching-cubes mesh, **vertex colours** with the default flags; optional simplify + hole fill (`with_mesh_postprocess`) and xatlas UV + 1024² baked texture (`with_texture_baking`). Vertex colours are dropped if postprocess is on and baking is off | `tdfy_dit/utils/postprocessing_utils.py:585-682` (`668-681`) |
| Mesh frame | Canonical object frame, roughly the unit cube `[-0.5, 0.5]³` (voxel grid `coords/64 - 0.5`), **rotated Z-up → Y-up** before export. No metric scale | `postprocessing_utils.py:666`, `inference_pipeline_pointmap.py:442` |
| Pose / layout | `rotation/translation/scale` map the (Z-up) object frame into the camera frame: `p_cam = (s·p) @ R(q) + t` (PyTorch3D row-vector `Transform3d`); camera frame is PyTorch3D (+X left, +Y up, +Z forward). Units are those of the depth model's pointmap (MoGe), normalised by a scale/shift-invariant pose decoder — **not guaranteed metric** | `transforms_3d.py:20-30`, `scene_visualizer.py:169-195`, `inference_pipeline_pointmap.py:26-41`, `inference_utils.py:540-566` |
| Hardware | "A NVIDIA GPU with at least 32 Gb of VRAM", linux-64 | `doc/setup.md` |
| Licence | **SAM License** (Meta, custom; redistribution must carry the licence; trade-control clauses). Code *and* weights | `LICENSE`, `README.md` |
| Weights | Hugging Face `facebook/sam-3d-objects`, **gated (manual approval)**: request access, `hf auth login`, `hf download` → `checkpoints/hf/pipeline.yaml` + checkpoints. Not available in sanctioned jurisdictions | `doc/setup.md` §2; HF API reports `"gated": "manual"` |

**CPU?** Not practical. The pipeline defaults to `device="cuda"`
(`inference_pipeline.py:74`), calls `torch.cuda.current_device()` in its
constructor (`:102`, raises on CPU-only torch), loads every checkpoint with
`load_file(ckpt_path, device="cuda")` (`:274`), autocasts with
`device_type="cuda"` (`:674`, `:752`, `inference_pipeline_pointmap.py:270`),
and has ~56 hard-coded `.cuda()` / `device="cuda"` sites across the mesh
decoder, FlexiCubes, sparse tensors and renderers
(e.g. `modules/sparse/basic.py:242`, `decoder_mesh.py:105`, `cube2mesh.py:55`).
Dependencies are CUDA builds: `spconv-cu121`, `xformers`, `flash_attn`,
`cuda-python`, `nvidia-cuda-nvcc-cu12`, `kaolin` (cu121 wheels), `gsplat`
(CUDA kernels), `pytorch3d` from source (`requirements*.txt`); and
`notebook/inference.py:5` sets `CUDA_HOME=$CONDA_PREFIX` and imports kaolin,
pytorch3d at module load. Porting would mean patching dozens of call sites,
replacing spconv with a CPU sparse-conv backend and running a multi-billion-
parameter two-stage flow model on CPU — hours per object even if it worked.

## 2. Conventions

* Base URL: whatever the user configures (`$SYNTH_IMAGE_TO_3D_URL`), e.g.
  `http://gpu-box:8765`. All routes live under `/v1`.
* Auth (optional): `Authorization: Bearer <token>`. Servers with a token
  reply `401` + `WWW-Authenticate: Bearer` without it. `GET /v1/health` is
  always unauthenticated.
* Errors: non-2xx responses carry JSON
  `{"error": {"code": "<snake_case>", "message": "<human text>"}}`.
* JSON everywhere except uploads (multipart) and result files (binary).

### Returned mesh coordinates

| `frame` | Meaning | `units` | `scale_known` |
|---|---|---|---|
| `object` (default) | Object-centric, centred on the bbox, **glTF Y-up**. Fits a unit cube. Forward axis is whatever the model's canonical frame is (`forward_axis` says so if known) | `normalized` | `false` |
| `camera` (optional) | Object placed where it was seen: glTF camera convention (+X right, +Y up, camera looks down −Z, origin = camera centre) | `m` if the server knows the depth is metric, else `depth_model` | `true` only if `units == "m"` |

Synthesizer prefers metres; when `scale_known` is `false` it rescales the
asset from the real-world size the user states.

## 3. Endpoints

### `GET /v1/health` → 200
`{"ok": true, "api_version": "1"}` — liveness probe, no auth.

### `GET /v1/info` → 200
```json
{
  "api_version": "1",
  "server": {"name": "synthesizer-sam3d-reference", "version": "0.1.0"},
  "engine": "sam3d",
  "model": {"id": "facebook/sam-3d-objects", "version": "f91db411c50e"},
  "licence": "SAM License (Meta) - https://github.com/facebookresearch/sam-3d-objects/blob/main/LICENSE",
  "device": "cuda",
  "capabilities": {
    "accepts_mask": true,
    "requires_mask": true,
    "can_segment": [],
    "accepts_pointmap": true,
    "output_formats": ["glb", "ply"],
    "texture_modes": ["vertex_colors", "baked", "none"],
    "frames": ["object", "camera"],
    "max_image_px": 4096,
    "max_upload_bytes": 67108864
  },
  "auth_required": true
}
```
`can_segment` lists prompt kinds the server can turn into a mask itself
(`"text"`, `"points"`, `"box"`); empty means a mask is mandatory. Clients
should downscale images whose longest side exceeds `max_image_px`.

### `POST /v1/jobs` → 202
`multipart/form-data` parts:

| Part | Req. | Content | SAM 3D mapping |
|---|---|---|---|
| `image` | yes | PNG/JPEG/WebP. If RGBA and no `mask` part, alpha > 127 is the mask | `image` arg of `Inference.__call__` (RGB used) |
| `mask` | no* | PNG, same size; white (> 127) = object. If RGBA, its alpha is used | `mask` arg → `merge_mask_to_rgba` |
| `options` | no | JSON object, below | — |
| `pointmap` | no | `.npy` float32 HxWx3, PyTorch3D camera frame (only if `accepts_pointmap`) | `pointmap=` of `pipeline.run` |

\* Required unless the image has alpha, or the server `can_segment` and `options.prompt` is given.

`options` (unknown top-level keys → `400`; put model-specific keys in `extra`):

| Key | Type / default | SAM 3D mapping (`InferencePipelinePointMap.run`) |
|---|---|---|
| `seed` | int \| null = null | `seed` |
| `output_format` | `"glb"` (required of every server) \| `"ply"` (splat) … = `"glb"` | `output["glb"].export()` / `output["gs"].save_ply()` |
| `texture` | `"vertex_colors"` \| `"baked"` \| `"none"` = `"vertex_colors"` | `use_vertex_color`, `with_texture_baking` |
| `frame` | `"object"` \| `"camera"` = `"object"` | `camera` applies `rotation/translation/scale` |
| `mesh_postprocess` | bool = false | `with_mesh_postprocess` (simplify 95 %, fill holes) |
| `layout_postprocess` | bool = false | `with_layout_postprocess` (render-and-compare pose refinement) |
| `steps` | `{"stage1": int, "stage2": int}` = model default (25/25) | `stage1_inference_steps`, `stage2_inference_steps` |
| `prompt` | `{"text": str}` \| `{"points": [{"x","y","label"}]}` \| `{"box": [x0,y0,x1,y1]}` | only for servers that segment (SAM 3 in front of SAM 3D) |
| `pointmap_units` | `"m"` \| null | declares the uploaded pointmap metric → `scale_known` in `camera` frame |
| `extra` | object | free-form, engine-specific passthrough |

Response: `202 {"job_id": "…", "state": "queued", "status_url": "/v1/jobs/…"}`
plus a `Location` header. Validation errors are synchronous: `400 bad_request|bad_image|bad_mask`,
`413 image_too_large|payload_too_large`, `415`, `422 mask_required|empty_mask|unsupported_option`,
`503 busy` (queue full).

### `GET /v1/jobs/{id}` → 200
```json
{
  "job_id": "09aac4ae…", "state": "succeeded", "progress": 1.0, "message": "done",
  "error": null,
  "created_at": "2026-12-03T08:09:37Z", "started_at": "…", "finished_at": "…",
  "options": {"seed": 1, "output_format": "glb", "texture": "vertex_colors", "frame": "object"},
  "result": {
    "format": "glb", "media_type": "model/gltf-binary", "bytes": 388648, "sha256": "93ed…",
    "url": "/v1/jobs/09aac4ae…/result",
    "files": {"mesh.glb": "/v1/jobs/…/files/mesh.glb", "splat.ply": "/v1/jobs/…/files/splat.ply"},
    "frame": "object", "units": "normalized", "scale_known": false,
    "up_axis": "+Y", "forward_axis": "unspecified",
    "bbox_min": [-0.5, -0.31, -0.12], "bbox_max": [0.5, 0.31, 0.12],
    "vertex_count": 51234, "face_count": 102400, "texture": "vertex_colors",
    "pose": {"rotation_wxyz": [1,0,0,0], "translation": [0,0,2.1], "scale": [0.4,0.4,0.4],
             "convention": "pytorch3d_camera …"},
    "warnings": []
  }
}
```
`state` ∈ `queued | running | succeeded | failed | cancelled`; `progress` is
0–1 (coarse for SAM 3D, which has no progress callback). On `failed`,
`error = {"code", "message"}` (e.g. `engine_error`, `no_mesh`, `empty_mask`).
`result` is non-null only when `succeeded`. `pose` is `null` when the engine
does not estimate one. Unknown/expired id → `404 not_found`.

### `GET /v1/jobs/{id}/result` → 200
The primary file (`model/gltf-binary` for GLB), with
`Content-Disposition` and `X-Content-SHA256`. `409 not_ready` while
queued/running, `409 job_failed` if it failed.

### `GET /v1/jobs/{id}/files/{name}` → 200 (optional)
Any file listed in `result.files` (e.g. the Gaussian splat `splat.ply`).

### `DELETE /v1/jobs/{id}` → 200 (optional)
`{"state": "cancelled"}` (was queued), `"cancelling"` (running; result will be
discarded) or `"deleted"` (finished; frees memory). Servers may expire
finished jobs on their own (reference: 1 h).

## 4. Splats vs meshes

SAM 3D's primary output is a Gaussian splat; it *also* decodes a mesh when
the checkpoint config's `decode_formats` contains `"mesh"` (the class default
is `["gaussian", "mesh"]`, `inference_pipeline.py:70`). The contract's
required format is GLB because Synthesizer's renderers and physics need
triangles. If a server's model only yields a splat, it must either convert
it (e.g. TSDF/Poisson from rendered depth) or fail the job with
`no_mesh` and offer `"ply"` in `output_formats`. The reference SAM 3D engine
always attaches `splat.ply` as an extra file when present.

## 5. curl walk-through

```bash
URL=http://localhost:8765; AUTH="Authorization: Bearer $SAM3D_SERVER_TOKEN"

curl -s -H "$AUTH" $URL/v1/info

# photo + separate mask
curl -s -H "$AUTH" -F image=@mug.jpg -F mask=@mug_mask.png \
     -F 'options={"seed":42,"texture":"vertex_colors"};type=application/json' $URL/v1/jobs
# -> {"job_id":"3f2c…","state":"queued",...}

# RGBA cut-out (alpha = mask)
curl -s -H "$AUTH" -F image=@mug_cutout.png $URL/v1/jobs

curl -s -H "$AUTH" $URL/v1/jobs/3f2c…            # poll until "succeeded"
curl -s -H "$AUTH" -o mug.glb $URL/v1/jobs/3f2c…/result
curl -s -H "$AUTH" -o mug.ply $URL/v1/jobs/3f2c…/files/splat.ply   # if listed
curl -s -H "$AUTH" -X DELETE $URL/v1/jobs/3f2c…
```

## 6. Relation to hosted APIs

Hosted SAM 3D endpoints use the same submit → poll → fetch shape:
fal `fal-ai/sam-3/3d-objects` takes `image_url`, optional `mask_urls`,
`prompt` / `point_prompts` / `box_prompts` (SAM 3 segmentation), `seed`,
`pointmap_url`, `export_textured_glb`, and returns `model_glb`,
`gaussian_splat` and per-object `metadata` (`rotation` as x,y,z,w,
`translation`, `scale`). Our names map 1:1 (`texture="baked"` ≈
`export_textured_glb`; our `pose.rotation_wxyz` keeps SAM 3D's native w-first
order — note the difference). An adapter server could proxy fal, Atlas Cloud
or WaveSpeed behind this contract with no client change.

## 7. Implementing another model

Implement the four required routes (`health`, `info`, `POST jobs`,
`GET jobs/{id}`, `GET jobs/{id}/result`), always accept a mask, always offer
`glb`, fill `units`/`scale_known`/`up_axis` truthfully, and put model
licence text in `info.licence` — Synthesizer copies it into each asset's
provenance sidecar. In the reference server this is one `Engine` subclass
with a `run(rgb, mask, options, inputs, progress)` method.
