# SAM 3D reference server

A single-file, **stdlib-only** HTTP server (`server.py`: `http.server` +
`threading`, no FastAPI) that implements Synthesizer's
[image-to-3D API v1](../../docs/image-to-3d-api.md). Run it wherever you have
a GPU; point Synthesizer at it with `SYNTH_IMAGE_TO_3D_URL`.

| Engine | Needs | What it does |
|---|---|---|
| `mock` | Python ≥ 3.10, numpy, Pillow | No ML. Extrudes the mask silhouette into a coloured prism (normalised, Y-up GLB). For demos and tests on any laptop. |
| `sam3d` | Linux x86-64, NVIDIA GPU (upstream says ≥ 32 GB VRAM), the `sam3d-objects` env, gated weights | Runs Meta's [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) exactly as `notebook/inference.py` does and returns a GLB (+ the Gaussian splat as an extra file). **Untested** — written against upstream commit `f91db411` without a GPU or weights. |

SAM 3D does not run on CPU (hard-coded CUDA device, CUDA-only deps such as
spconv-cu121, flash-attn, xformers, gsplat, kaolin — see the API doc §1).

## Quick start (mock, any machine)

```bash
python services/sam3d_server/server.py --engine mock --port 8765
export SYNTH_IMAGE_TO_3D_URL=http://localhost:8765
python -c "from synthesizer.image_to_3d import image_to_3d; print(image_to_3d('cutout.png', 'out/obj.glb'))"
```

Flags: `--host` (default `127.0.0.1`), `--port` (8765), `--token` (or
`$SAM3D_SERVER_TOKEN`; requires `Authorization: Bearer …`), `--max-image-px`
(4096), `--max-upload-mb` (64), `--job-ttl-s` (3600), `--quiet`.
SAM 3D only: `--sam3d-repo`, `--sam3d-config` (default
`checkpoints/hf/pipeline.yaml` relative to the repo), `--compile`,
`--preload`, `--metric-depth` (declare that the configured depth model
outputs metres, so `frame=camera` results report `scale_known=true`).

Jobs are processed one at a time (one GPU), kept in memory, and expire after
`--job-ttl-s`. Restarting the server forgets all jobs.

## Hosting SAM 3D

### Licence and weights — your responsibility

SAM 3D Objects code **and** checkpoints are under Meta's
[SAM License](https://github.com/facebookresearch/sam-3d-objects/blob/main/LICENSE).
The checkpoints on Hugging Face (`facebook/sam-3d-objects`) are **gated with
manual approval**; you must request access yourself, accept the licence,
and download them with your own HF account. Synthesizer does not ship,
download or proxy the weights. If you expose your server to others you are
distributing access to SAM Materials — read the licence first. The server
reports the licence string in `GET /v1/info`, and Synthesizer records it in
every generated asset's `.json` sidecar.

### 1. Local GPU box

```bash
git clone https://github.com/facebookresearch/sam-3d-objects ~/sam-3d-objects
cd ~/sam-3d-objects
# follow doc/setup.md: mamba env create -f environments/default.yml, pip install -e '.[dev]',
# '.[p3d]', '.[inference]', ./patching/hydra, then (after HF approval):
hf auth login
hf download --repo-type model --local-dir checkpoints/hf-download --max-workers 1 facebook/sam-3d-objects
mv checkpoints/hf-download/checkpoints checkpoints/hf && rm -rf checkpoints/hf-download

mamba activate sam3d-objects
python /path/to/Synthesizer/services/sam3d_server/server.py --engine sam3d \
    --sam3d-repo ~/sam-3d-objects --port 8765 --preload
```

`server.py` needs nothing beyond what the `sam3d-objects` env already has.

### 2. Cloud VM (any provider with a ≥ 32 GB GPU, e.g. A100/H100/L40S-48GB)

Same as above, then expose it safely:

```bash
python server.py --engine sam3d --sam3d-repo ~/sam-3d-objects \
    --host 0.0.0.0 --port 8765 --token "$(openssl rand -hex 24)"
```

Prefer an SSH tunnel (`ssh -N -L 8765:localhost:8765 vm`) over opening the
port; if you must open it, put TLS in front (Caddy/nginx) — the token is
sent in clear over plain HTTP. On the Synthesizer side:

```bash
export SYNTH_IMAGE_TO_3D_URL=https://my-vm.example:8765
export SYNTH_IMAGE_TO_3D_TOKEN=<the token>
```

### 3. Docker (sketch, untested)

```dockerfile
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04
RUN apt-get update && apt-get install -y git wget && rm -rf /var/lib/apt/lists/*
RUN wget -qO /tmp/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
 && bash /tmp/mf.sh -b -p /opt/conda && rm /tmp/mf.sh
ENV PATH=/opt/conda/bin:$PATH
RUN git clone https://github.com/facebookresearch/sam-3d-objects /sam3d
WORKDIR /sam3d
RUN mamba env create -f environments/default.yml
SHELL ["mamba", "run", "-n", "sam3d-objects", "/bin/bash", "-c"]
ENV PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121" \
    PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
RUN pip install -e '.[dev]' && pip install -e '.[p3d]' && pip install -e '.[inference]' && ./patching/hydra
COPY server.py /srv/server.py
# Weights are NOT baked in: mount your own download at /sam3d/checkpoints/hf
EXPOSE 8765
CMD ["mamba", "run", "-n", "sam3d-objects", "python", "/srv/server.py", "--engine", "sam3d", \
     "--sam3d-repo", "/sam3d", "--host", "0.0.0.0", "--port", "8765", "--preload"]
```

```bash
docker run --gpus all -p 127.0.0.1:8765:8765 \
  -v ~/sam-3d-objects/checkpoints/hf:/sam3d/checkpoints/hf:ro \
  -e SAM3D_SERVER_TOKEN=... sam3d-server
```

## What the SAM 3D engine does (and what is untested)

* Calls `Inference(config, compile)` and then `inference._pipeline.run(...)`
  with the same arguments `Inference.__call__` uses, except that
  `texture`, `mesh_postprocess`, `layout_postprocess`, `steps` and
  `pointmap` come from the job options (defaults equal upstream's).
* `frame="object"`: exports `output["glb"]` (a `trimesh.Trimesh`, already
  Y-up, ~unit cube) as GLB; `units="normalized"`, `scale_known=false`.
* `frame="camera"` (math checked against upstream's own `make_scene` /
  `compose_transform` code and unit-tested, but not yet run on real model output): undoes the Z-up→Y-up rotation,
  applies the predicted pose (`p @ R(q) * s + t`, PyTorch3D convention) and
  converts PyTorch3D camera axes to glTF camera axes (flip X and Z).
* The Gaussian splat is saved with `output["gs"].save_ply()` and attached as
  `splat.ply`; `output_format="ply"` makes it the primary result. If the
  checkpoint config decodes no mesh, GLB jobs fail with `no_mesh`.
* `texture="vertex_colors"` + `mesh_postprocess=true` yields an uncoloured
  mesh (upstream behaviour, `postprocessing_utils.py:668`); a warning is
  added to `result.warnings`.
* Segmentation (text/point prompts) is **not** built in; SAM 3D needs a
  mask. Put SAM / SAM 3 in front by subclassing `Engine` and advertising
  `can_segment`.

## Adding another model

Subclass `Engine` in `server.py`, set `model_id`, `licence`, capability
fields, and implement `run(rgb, mask, options, inputs, progress) ->
EngineResult(files={"mesh.glb": (bytes, "model/gltf-binary")},
primary="mesh.glb", metadata={"frame": ..., "units": ..., "scale_known": ...,
"up_axis": "+Y", ...})`. Raise `JobFailed(code, message)` for clean failures.
