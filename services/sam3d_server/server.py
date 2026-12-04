#!/usr/bin/env python3
"""Reference server for the Synthesizer image-to-3D HTTP API (v1).

Implements the contract in ``docs/image-to-3d-api.md`` with nothing but the
Python standard library for HTTP (``http.server`` + ``threading``), so it drops
into any environment that can already run your model -- including the
``sam3d-objects`` conda env, without adding FastAPI/uvicorn to it.

Engines (pluggable, chosen with ``--engine``):

* ``mock``  -- no ML. Extrudes the object mask into a voxel "prism" coloured
  from the photo and returns it as GLB. Needs numpy + Pillow only. Lets the
  whole Synthesizer flow be demoed and tested on a laptop without a GPU.
* ``sam3d`` -- Meta's SAM 3D Objects
  (https://github.com/facebookresearch/sam-3d-objects, read at commit
  f91db411c50efee93d8db7aeb323885650f6f722). Imported lazily from a local
  clone; needs a CUDA GPU (setup docs say >= 32 GB VRAM) and the gated
  checkpoints that *you* obtain from Hugging Face under Meta's SAM Licence.

Usage::

    python server.py --engine mock  --port 8765 [--token SECRET]
    python server.py --engine sam3d --port 8765 --token SECRET \\
        --sam3d-repo ~/sam-3d-objects --sam3d-config checkpoints/hf/pipeline.yaml

Jobs run one at a time on a single worker thread (one GPU = one job), are
kept in memory and expire after ``--job-ttl-s`` seconds.
"""

from __future__ import annotations

import argparse
import email.parser
import email.policy
import hashlib
import hmac
import io
import json
import os
import queue
import struct
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import urlsplit

API_VERSION = "1"
SERVER_NAME = "synthesizer-sam3d-reference"
SERVER_VERSION = "0.1.0"
SAM3D_COMMIT = "f91db411c50efee93d8db7aeb323885650f6f722"

GLB_MEDIA_TYPE = "model/gltf-binary"
PLY_MEDIA_TYPE = "application/octet-stream"  # no registered type for .ply

TEXTURE_MODES = ("vertex_colors", "baked", "none")
FRAMES = ("object", "camera")

ProgressFn = Callable[[float, str], None]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ApiError(Exception):
    """An error that maps to ``{"error": {"code", "message"}}`` + HTTP status."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class JobFailed(Exception):
    """Raised by an engine to fail a job with a machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------- #
# Engines
# --------------------------------------------------------------------------- #


@dataclass
class EngineResult:
    """What an engine returns: named files + metadata for ``result``."""

    files: dict[str, tuple[bytes, str]]  # name -> (bytes, media type)
    primary: str  # key of ``files`` served by GET /v1/jobs/{id}/result
    metadata: dict[str, Any] = field(default_factory=dict)


class Engine:
    """Base class. Subclasses implement :meth:`run` (called on the worker thread)."""

    name = "base"
    model_id = "none"
    model_version = "0"
    licence = "unspecified"
    device = "cpu"
    accepts_mask = True
    requires_mask = True
    can_segment: list[str] = []  # e.g. ["text", "points", "box"]
    accepts_pointmap = False
    output_formats = ["glb"]
    texture_modes = ["vertex_colors"]
    frames = ["object"]

    def load(self) -> None:  # pragma: no cover - trivial default
        """Load weights. Called once, on the worker thread, before the first job."""

    def run(self, rgb, mask, options: dict, inputs: dict, progress: ProgressFn) -> EngineResult:
        raise NotImplementedError


def _require_numpy():
    try:
        import numpy as np  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("this engine needs numpy (pip install numpy)") from exc
    return np


class MockEngine(Engine):
    """No-ML engine: extrudes the mask silhouette into a coloured voxel prism.

    The result is a closed mesh, centred on the origin, Y-up, +Z towards the
    camera, scaled so its longest side is 1.0 (``units="normalized"``,
    ``scale_known=False``) -- the same conventions a real engine reports in
    ``frame="object"``.

    Test hooks via ``options.extra``: ``{"fail": "message"}`` fails the job,
    ``{"delay_s": 3}`` sleeps before finishing.
    """

    name = "mock"
    model_id = "mock/extruded-silhouette"
    model_version = "1"
    licence = "Apache-2.0 (mock output, no model weights)"
    can_segment: list[str] = []
    output_formats = ["glb"]
    texture_modes = ["vertex_colors", "none"]
    frames = ["object"]

    def __init__(self, grid: int = 48, depth_ratio: float = 0.25):
        self.grid = grid
        self.depth_ratio = depth_ratio

    def run(self, rgb, mask, options, inputs, progress):
        np = _require_numpy()
        extra = options.get("extra") or {}
        delay = float(extra.get("delay_s", 0) or 0)
        steps = 5
        for i in range(steps):
            progress(0.1 + 0.8 * i / steps, f"mock step {i + 1}/{steps}")
            if delay:
                time.sleep(delay / steps)
        if extra.get("fail"):
            raise JobFailed("engine_error", str(extra["fail"]))
        if options.get("frame", "object") != "object":
            raise JobFailed("unsupported_option", "mock engine only supports frame='object'")

        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            raise JobFailed("empty_mask", "the mask selects no pixels")
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop_m = mask[y0:y1, x0:x1]
        crop_c = rgb[y0:y1, x0:x1].astype(np.float32)
        h, w = crop_m.shape
        cell = max(1, int(np.ceil(max(h, w) / self.grid)))
        gh, gw = int(np.ceil(h / cell)), int(np.ceil(w / cell))
        occ = np.zeros((gh, gw), bool)
        col = np.zeros((gh, gw, 3), np.float32)
        for gy in range(gh):
            for gx in range(gw):
                m = crop_m[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell]
                if m.mean() >= 0.5:
                    occ[gy, gx] = True
                    c = crop_c[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell][m]
                    col[gy, gx] = c.mean(axis=0) if len(c) else 128
        if not occ.any():  # very thin object: keep any touched cell
            for gy in range(gh):
                for gx in range(gw):
                    occ[gy, gx] = crop_m[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell].any()
            col[:] = crop_c[crop_m].mean(axis=0)

        progress(0.92, "building mesh")
        positions, colors, indices = _extrude_grid(np, occ, col, self.depth_ratio)
        if options.get("texture") == "none":
            colors = None
        glb = write_glb(positions, indices, colors)
        lo, hi = positions.min(axis=0), positions.max(axis=0)
        meta = {
            "frame": "object",
            "units": "normalized",
            "scale_known": False,
            "up_axis": "+Y",
            "forward_axis": "+Z",
            "bbox_min": [round(float(v), 6) for v in lo],
            "bbox_max": [round(float(v), 6) for v in hi],
            "vertex_count": int(len(positions)),
            "face_count": int(len(indices) // 3),
            "texture": "none" if colors is None else "vertex_colors",
            "pose": None,
            "mask_bbox_px": [int(x0), int(y0), int(x1), int(y1)],
        }
        return EngineResult(files={"mesh.glb": (glb, GLB_MEDIA_TYPE)}, primary="mesh.glb", metadata=meta)


def _extrude_grid(np, occ, col, depth_ratio):
    """Voxel-extrude an occupancy grid. Image rows go to -Y, columns to +X."""
    gh, gw = occ.shape
    s = 1.0 / max(gh, gw)
    half_d = depth_ratio / 2.0
    pos, cols, idx = [], [], []

    def quad(a, b, c, d, rgb):
        base = len(pos)
        pos.extend([a, b, c, d])
        cols.extend([rgb] * 4)
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    cx, cy = gw * s / 2.0, gh * s / 2.0
    for gy in range(gh):
        for gx in range(gw):
            if not occ[gy, gx]:
                continue
            xa, xb = gx * s - cx, (gx + 1) * s - cx
            ya, yb = cy - (gy + 1) * s, cy - gy * s  # ya < yb
            za, zb = -half_d, half_d
            c = tuple(col[gy, gx] / 255.0)
            # front (+Z) and back (-Z), counter-clockwise seen from outside
            quad((xa, ya, zb), (xb, ya, zb), (xb, yb, zb), (xa, yb, zb), c)
            quad((xb, ya, za), (xa, ya, za), (xa, yb, za), (xb, yb, za), c)
            if gx == 0 or not occ[gy, gx - 1]:  # -X
                quad((xa, ya, za), (xa, ya, zb), (xa, yb, zb), (xa, yb, za), c)
            if gx == gw - 1 or not occ[gy, gx + 1]:  # +X
                quad((xb, ya, zb), (xb, ya, za), (xb, yb, za), (xb, yb, zb), c)
            if gy == gh - 1 or not occ[gy + 1, gx]:  # -Y (row below)
                quad((xa, ya, za), (xb, ya, za), (xb, ya, zb), (xa, ya, zb), c)
            if gy == 0 or not occ[gy - 1, gx]:  # +Y (row above)
                quad((xa, yb, zb), (xb, yb, zb), (xb, yb, za), (xa, yb, za), c)
    positions = np.asarray(pos, np.float32)
    # recentre on the bbox so the object sits at the origin
    positions -= (positions.min(axis=0) + positions.max(axis=0)) / 2.0
    return positions, np.asarray(cols, np.float32), np.asarray(idx, np.uint32)


def write_glb(positions, indices, colors=None) -> bytes:
    """Minimal glTF 2.0 binary writer (one mesh, optional COLOR_0). numpy only."""
    import numpy as np

    positions = np.ascontiguousarray(positions, np.float32)
    indices = np.ascontiguousarray(indices, np.uint32)
    chunks, views, accessors = [], [], []
    offset = 0

    def add(data: bytes, target: int, accessor: dict):
        nonlocal offset
        pad = (-len(data)) % 4
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        chunks.append(data + b"\x00" * pad)
        offset += len(data) + pad
        accessor["bufferView"] = len(views) - 1
        accessors.append(accessor)
        return len(accessors) - 1

    pos_acc = add(positions.tobytes(), 34962, {
        "componentType": 5126, "count": len(positions), "type": "VEC3",
        "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist(),
    })
    attrs = {"POSITION": pos_acc}
    if colors is not None:
        c = np.ascontiguousarray(np.clip(colors, 0, 1), np.float32)
        attrs["COLOR_0"] = add(c.tobytes(), 34962, {"componentType": 5126, "count": len(c), "type": "VEC3"})
    idx_acc = add(indices.tobytes(), 34963, {"componentType": 5125, "count": len(indices), "type": "SCALAR"})
    gltf = {
        "asset": {"version": "2.0", "generator": f"{SERVER_NAME} {SERVER_VERSION}"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "object"}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": idx_acc, "mode": 4}]}],
        "buffers": [{"byteLength": offset}],
        "bufferViews": views,
        "accessors": accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    binary = b"".join(chunks)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<I4s", len(js), b"JSON") + js
            + struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


class Sam3dEngine(Engine):
    """SAM 3D Objects, called the way ``notebook/inference.py`` does.

    UNTESTED: written against commit f91db411 without a GPU or the gated
    checkpoints. Every call below is cited to the upstream file it mirrors.

    * ``Inference(config, compile)`` -- notebook/inference.py:83-92 (forces
      ``rendering_engine="pytorch3d"`` to avoid nvdiffrast).
    * mask -> RGBA alpha -- ``Inference.merge_mask_to_rgba`` (inference.py:94).
    * ``Inference.__call__`` (inference.py:101-122) hard-codes the run flags,
      so we call ``inference._pipeline.run`` (InferencePipelinePointMap.run,
      sam3d_objects/pipeline/inference_pipeline_pointmap.py:385) with the same
      arguments, but taken from the job options. Defaults equal __call__'s.
    * ``output["glb"]`` is a ``trimesh.Trimesh`` built by
      ``postprocessing_utils.to_glb`` (tdfy_dit/utils/postprocessing_utils.py:585),
      already rotated Z-up -> Y-up (line 666); ``None`` if the pipeline config
      does not decode a mesh.
    * ``output["gs"]`` is the Gaussian splat; ``.save_ply(path)`` as in demo.py.
    * ``output["rotation"|"translation"|"scale"]`` is the object->camera pose
      (quaternion w,x,y,z; PyTorch3D camera frame; scale is isotropic) from
      the pose decoder (pipeline/inference_utils.py:562-566).
    """

    name = "sam3d"
    model_id = "facebook/sam-3d-objects"
    model_version = SAM3D_COMMIT[:12]
    licence = "SAM License (Meta) - https://github.com/facebookresearch/sam-3d-objects/blob/main/LICENSE"
    device = "cuda"
    can_segment: list[str] = []  # SAM 3D needs a mask; segmentation is SAM/SAM 3's job
    accepts_pointmap = True
    output_formats = ["glb", "ply"]
    texture_modes = ["vertex_colors", "baked", "none"]
    frames = ["object", "camera"]

    # object (GLB, Y-up) -> local Z-up frame the pose applies to; inverse of
    # postprocessing_utils.py:666  `vertices @ [[1,0,0],[0,0,-1],[0,1,0]]`
    _YUP_FROM_ZUP = ((1, 0, 0), (0, 0, -1), (0, 1, 0))

    def __init__(self, repo: str, config: str, compile: bool = False, metric_depth: bool = False):
        self.repo = os.path.abspath(os.path.expanduser(repo))
        cfg = os.path.expanduser(config)
        self.config = cfg if os.path.isabs(cfg) else os.path.join(self.repo, cfg)
        self.compile = compile
        self.metric_depth = metric_depth
        self._inference = None

    def load(self):
        if self._inference is not None:
            return
        if not os.path.isfile(self.config):
            raise RuntimeError(
                f"SAM 3D config not found: {self.config}. Download the gated checkpoints from "
                "https://huggingface.co/facebook/sam-3d-objects (see doc/setup.md upstream)."
            )
        nb = os.path.join(self.repo, "notebook")
        if nb not in sys.path:
            sys.path.insert(0, nb)  # same as demo.py: sys.path.append("notebook")
        os.environ.setdefault("CONDA_PREFIX", sys.prefix)  # inference.py:5 reads it unconditionally
        from inference import Inference  # type: ignore  # noqa: E402  (upstream module)

        self._inference = Inference(self.config, compile=self.compile)

    def run(self, rgb, mask, options, inputs, progress):  # pragma: no cover - needs GPU + weights
        import numpy as np
        import tempfile

        self.load()
        inf = self._inference
        texture = options.get("texture", "vertex_colors")
        fmt = options.get("output_format", "glb")
        frame = options.get("frame", "object")
        steps = options.get("steps") or {}
        mesh_post = bool(options.get("mesh_postprocess", False))
        warnings = []
        if texture == "vertex_colors" and mesh_post:
            # to_glb only attaches vertex colours when both postprocess and
            # baking are off (postprocessing_utils.py:668-670).
            warnings.append("vertex colours are dropped upstream when mesh_postprocess=true")

        pointmap = None
        if inputs.get("pointmap") is not None:
            import torch
            pointmap = torch.from_numpy(np.load(io.BytesIO(inputs["pointmap"])).astype(np.float32))

        progress(0.05, "running SAM 3D")
        rgba = inf.merge_mask_to_rgba(rgb, mask)
        out = inf._pipeline.run(
            rgba,
            None,
            options.get("seed"),
            stage1_only=False,
            with_mesh_postprocess=mesh_post,
            with_texture_baking=(texture == "baked"),
            with_layout_postprocess=bool(options.get("layout_postprocess", False)),
            use_vertex_color=(texture == "vertex_colors"),
            stage1_inference_steps=steps.get("stage1"),
            stage2_inference_steps=steps.get("stage2"),
            pointmap=pointmap,
        )
        progress(0.9, "exporting")

        def flat(t):
            return [float(v) for v in t.detach().reshape(-1).cpu().tolist()]

        pose = {
            "rotation_wxyz": flat(out["rotation"]),
            "translation": flat(out["translation"]),
            "scale": flat(out["scale"]),
            "convention": "pytorch3d_camera (X left, Y up, Z forward); p_cam = (s*p_local) @ R(q) + t; "
                          "p_local is the Z-up object frame (glb vertices @ [[1,0,0],[0,0,1],[0,-1,0]])",
        }

        files: dict[str, tuple[bytes, str]] = {}
        meta: dict[str, Any] = {"pose": pose, "warnings": warnings, "texture": texture}
        if out.get("gs") is not None:
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "splat.ply")
                out["gs"].save_ply(p)
                with open(p, "rb") as fh:
                    files["splat.ply"] = (fh.read(), PLY_MEDIA_TYPE)

        mesh = out.get("glb")
        if fmt == "glb":
            if mesh is None:
                raise JobFailed("no_mesh", "the SAM 3D pipeline config did not decode a mesh "
                                "(decode_formats lacks 'mesh'); request output_format='ply' for the splat")
            if frame == "camera":
                mesh = mesh.copy()
                mesh.vertices = self._object_to_gltf_camera(np, mesh.vertices, pose)
                meta.update(frame="camera", forward_axis="-Z (camera looks down -Z)",
                            units="m" if self.metric_depth or options.get("pointmap_units") == "m" else "depth_model",
                            scale_known=bool(self.metric_depth or options.get("pointmap_units") == "m"))
            else:
                meta.update(frame="object", units="normalized", scale_known=False, forward_axis="unspecified")
            files["mesh.glb"] = (mesh.export(file_type="glb"), GLB_MEDIA_TYPE)
            v = np.asarray(mesh.vertices)
            meta.update(up_axis="+Y", bbox_min=v.min(0).tolist(), bbox_max=v.max(0).tolist(),
                        vertex_count=int(len(v)), face_count=int(len(mesh.faces)))
            primary = "mesh.glb"
        else:
            if "splat.ply" not in files:
                raise JobFailed("no_splat", "the SAM 3D pipeline produced no Gaussian splat")
            meta.update(frame="object", units="normalized", scale_known=False, up_axis="+Z (splat is not rotated)")
            primary = "splat.ply"
        return EngineResult(files=files, primary=primary, metadata=meta)

    def _object_to_gltf_camera(self, np, vertices, pose):
        """Apply the predicted pose, then PyTorch3D camera -> glTF camera axes.

        Checked against upstream f91db411 (make_scene / SceneVisualizer.object_pointcloud /
        compose_transform / camera_to_pytorch3d_camera); not yet run on real model output.
        """
        v = np.asarray(vertices, np.float64) @ np.asarray(self._YUP_FROM_ZUP, np.float64).T  # back to Z-up local
        w, x, y, z = (float(c) for c in pose["rotation_wxyz"])
        # pytorch3d.transforms.quaternion_to_matrix, including its 2/|q|^2 factor: the pose head's
        # quaternion is not normalised upstream, so a unit-norm formula would skew the mesh.
        k = 2.0 / (w * w + x * x + y * y + z * z)
        # Transform3d is row-vector: p @ R
        R = np.array([
            [1 - k * (y * y + z * z), k * (x * y - z * w), k * (x * z + y * w)],
            [k * (x * y + z * w), 1 - k * (x * x + z * z), k * (y * z - x * w)],
            [k * (x * z - y * w), k * (y * z + x * w), 1 - k * (x * x + y * y)],
        ])
        s = np.asarray(pose["scale"][:3])
        t = np.asarray(pose["translation"][:3])
        p_cam = (v * s) @ R + t
        # PyTorch3D camera (+X left, +Y up, +Z forward) -> glTF camera (+X right, +Y up, -Z forward)
        return p_cam * np.array([-1.0, 1.0, -1.0])


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #


@dataclass
class Job:
    id: str
    options: dict
    rgb: Any
    mask: Any
    inputs: dict
    created: float = field(default_factory=time.time)
    state: str = "queued"
    progress: float = 0.0
    message: str = "queued"
    error: dict | None = None
    result: EngineResult | None = None
    started: float | None = None
    finished: float | None = None
    cancelled: bool = False

    def public(self) -> dict:
        d = {
            "job_id": self.id,
            "state": self.state,
            "progress": round(self.progress, 4),
            "message": self.message,
            "error": self.error,
            "created_at": _iso(self.created),
            "started_at": _iso(self.started),
            "finished_at": _iso(self.finished),
            "options": self.options,
            "result": None,
        }
        if self.state == "succeeded" and self.result is not None:
            data, media = self.result.files[self.result.primary]
            d["result"] = {
                "format": self.result.primary.rsplit(".", 1)[-1],
                "media_type": media,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "url": f"/v1/jobs/{self.id}/result",
                "files": {name: f"/v1/jobs/{self.id}/files/{name}" for name in self.result.files},
                **self.result.metadata,
            }
        return d


def _iso(t: float | None) -> str | None:
    return None if t is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


class App:
    """Job store + single worker thread around an :class:`Engine`."""

    def __init__(self, engine: Engine, token: str | None = None, max_image_px: int = 4096,
                 max_upload_mb: float = 64, job_ttl_s: float = 3600, max_queue: int = 16):
        self.engine = engine
        self.token = token or None
        self.max_image_px = max_image_px
        self.max_upload_bytes = int(max_upload_mb * 1024 * 1024)
        self.job_ttl_s = job_ttl_s
        self.max_queue = max_queue
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.worker = threading.Thread(target=self._work, name="image-to-3d-worker", daemon=True)
        self.worker.start()

    # info -------------------------------------------------------------- #
    def info(self) -> dict:
        e = self.engine
        return {
            "api_version": API_VERSION,
            "server": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "engine": e.name,
            "model": {"id": e.model_id, "version": e.model_version},
            "licence": e.licence,
            "device": e.device,
            "capabilities": {
                "accepts_mask": e.accepts_mask,
                "requires_mask": e.requires_mask,
                "can_segment": list(e.can_segment),
                "accepts_pointmap": e.accepts_pointmap,
                "output_formats": list(e.output_formats),
                "texture_modes": list(e.texture_modes),
                "frames": list(e.frames),
                "max_image_px": self.max_image_px,
                "max_upload_bytes": self.max_upload_bytes,
            },
            "auth_required": self.token is not None,
        }

    # jobs -------------------------------------------------------------- #
    def submit(self, rgb, mask, options: dict, inputs: dict) -> Job:
        self._expire()
        with self.lock:
            active = sum(1 for j in self.jobs.values() if j.state in ("queued", "running"))
            if active >= self.max_queue:
                raise ApiError(503, "busy", f"queue full ({active} jobs); retry later")
            job = Job(id=uuid.uuid4().hex, options=options, rgb=rgb, mask=mask, inputs=inputs)
            self.jobs[job.id] = job
        self.queue.put(job.id)
        return job

    def get(self, job_id: str) -> Job:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise ApiError(404, "not_found", f"no job {job_id!r} (unknown or expired)")
        return job

    def delete(self, job_id: str) -> dict:
        job = self.get(job_id)
        with self.lock:
            if job.state == "queued":
                job.state, job.message, job.cancelled = "cancelled", "cancelled before start", True
                job.finished = time.time()
                return {"job_id": job_id, "state": "cancelled"}
            if job.state == "running":
                job.cancelled = True  # result is discarded when the engine returns
                return {"job_id": job_id, "state": "cancelling"}
            del self.jobs[job_id]
            return {"job_id": job_id, "state": "deleted"}

    def stop(self):
        self.queue.put(None)

    def _expire(self):
        cutoff = time.time() - self.job_ttl_s
        with self.lock:
            for jid in [j.id for j in self.jobs.values() if j.finished and j.finished < cutoff]:
                del self.jobs[jid]

    def _work(self):
        loaded = False
        while True:
            jid = self.queue.get()
            if jid is None:
                return
            with self.lock:
                job = self.jobs.get(jid)
                if job is None or job.state != "queued":
                    continue
                job.state, job.started, job.message = "running", time.time(), "starting"

            def progress(p: float, msg: str, _job=job):
                _job.progress = max(_job.progress, min(1.0, float(p)))
                _job.message = msg

            try:
                if not loaded:
                    progress(0.01, "loading model")
                    self.engine.load()
                    loaded = True
                res = self.engine.run(job.rgb, job.mask, job.options, job.inputs, progress)
                with self.lock:
                    if job.cancelled:
                        job.state, job.message = "cancelled", "cancelled while running"
                    else:
                        job.result, job.state, job.progress, job.message = res, "succeeded", 1.0, "done"
            except JobFailed as exc:
                job.state, job.message = "failed", exc.message
                job.error = {"code": exc.code, "message": exc.message}
            except Exception as exc:  # engine crash -> failed job, server keeps running
                traceback.print_exc()
                job.state, job.message = "failed", f"{type(exc).__name__}: {exc}"
                job.error = {"code": "engine_error", "message": job.message}
            finally:
                job.finished = time.time()
                job.rgb = job.mask = None  # free memory
                job.inputs = {}


# --------------------------------------------------------------------------- #
# Request parsing
# --------------------------------------------------------------------------- #


def parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[bytes, str | None]]:
    """Parse multipart/form-data with the stdlib ``email`` package.

    Returns ``{field_name: (bytes, filename_or_None)}``.
    """
    head = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(head + body)
    if not msg.is_multipart():
        raise ApiError(400, "bad_request", "expected multipart/form-data")
    out = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        out[name] = (part.get_payload(decode=True) or b"", part.get_filename())
    return out


def validate_options(raw: dict, engine: Engine) -> dict:
    if not isinstance(raw, dict):
        raise ApiError(400, "bad_request", "options must be a JSON object")
    known = {"seed", "output_format", "texture", "frame", "mesh_postprocess", "layout_postprocess",
             "steps", "prompt", "pointmap_units", "extra"}
    unknown = set(raw) - known
    if unknown:
        raise ApiError(400, "bad_request", f"unknown option(s): {sorted(unknown)}; put model-specific keys in 'extra'")
    o = dict(raw)
    o.setdefault("seed", None)
    o.setdefault("output_format", "glb")
    o.setdefault("texture", "vertex_colors")
    o.setdefault("frame", "object")
    if o["seed"] is not None and not isinstance(o["seed"], int):
        raise ApiError(400, "bad_request", "seed must be an integer or null")
    if o["output_format"] not in engine.output_formats:
        raise ApiError(422, "unsupported_option", f"output_format {o['output_format']!r} not in {engine.output_formats}")
    if o["texture"] not in engine.texture_modes:
        raise ApiError(422, "unsupported_option", f"texture {o['texture']!r} not in {engine.texture_modes}")
    if o["frame"] not in engine.frames:
        raise ApiError(422, "unsupported_option", f"frame {o['frame']!r} not in {engine.frames}")
    steps = o.get("steps")
    if steps is not None and (not isinstance(steps, dict) or set(steps) - {"stage1", "stage2"}):
        raise ApiError(400, "bad_request", "steps must be {'stage1': int, 'stage2': int}")
    if o.get("extra") is not None and not isinstance(o["extra"], dict):
        raise ApiError(400, "bad_request", "extra must be a JSON object")
    return o


def decode_inputs(parts: dict, options: dict, app: App):
    """-> (rgb uint8 HxWx3, mask bool HxW, inputs dict). Needs numpy + Pillow."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ApiError(500, "server_misconfigured", "server needs numpy and Pillow to decode images") from exc
    if "image" not in parts:
        raise ApiError(400, "bad_request", "missing required multipart field 'image'")
    try:
        img = Image.open(io.BytesIO(parts["image"][0]))
        img.load()
    except Exception as exc:
        raise ApiError(400, "bad_image", f"cannot decode 'image': {exc}") from exc
    if max(img.size) > app.max_image_px:
        raise ApiError(413, "image_too_large", f"image is {img.size[0]}x{img.size[1]}; longest side must be <= {app.max_image_px}")
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    rgba = np.asarray(img.convert("RGBA"))
    rgb = np.ascontiguousarray(rgba[..., :3])
    mask = None
    if "mask" in parts:
        try:
            m = Image.open(io.BytesIO(parts["mask"][0]))
            m.load()
        except Exception as exc:
            raise ApiError(400, "bad_mask", f"cannot decode 'mask': {exc}") from exc
        if m.size != img.size:
            raise ApiError(400, "bad_mask", f"mask is {m.size[0]}x{m.size[1]} but image is {img.size[0]}x{img.size[1]}")
        if m.mode in ("RGBA", "LA"):
            mask = np.asarray(m)[..., -1] > 127
        else:
            mask = np.asarray(m.convert("L")) > 127
    elif has_alpha and (rgba[..., 3] < 255).any():
        mask = rgba[..., 3] > 127
    if mask is None:
        prompt = options.get("prompt")
        if app.engine.can_segment and prompt:
            pass  # engine segments from the prompt
        elif app.engine.can_segment:
            raise ApiError(422, "mask_required", "send a 'mask' part, an RGBA image, or options.prompt")
        else:
            raise ApiError(422, "mask_required", "this server cannot segment: send a 'mask' PNG "
                           "(white = object) or an RGBA image whose alpha is the object")
    elif not mask.any():
        raise ApiError(422, "empty_mask", "the mask selects no pixels")
    if options.get("prompt") and not app.engine.can_segment:
        raise ApiError(422, "unsupported_option", "this server cannot segment; drop options.prompt and send a mask")
    inputs = {}
    if "pointmap" in parts:
        if not app.engine.accepts_pointmap:
            raise ApiError(422, "unsupported_option", "this server does not accept a pointmap")
        inputs["pointmap"] = parts["pointmap"][0]
    return rgb, mask, inputs


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #


class Handler(BaseHTTPRequestHandler):
    server_version = f"{SERVER_NAME}/{SERVER_VERSION}"
    protocol_version = "HTTP/1.1"
    app: App  # set on the subclass made by make_server

    def log_message(self, fmt, *args):  # quieter default log line
        if not getattr(self.server, "quiet", False):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # helpers ----------------------------------------------------------- #
    def _send(self, status: int, body: bytes, ctype: str, headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj: Any, headers: dict | None = None):
        self._send(status, json.dumps(obj).encode(), "application/json", headers)

    def _error(self, err: ApiError):
        headers = {"WWW-Authenticate": "Bearer"} if err.status == 401 else None
        self._json(err.status, {"error": {"code": err.code, "message": err.message}}, headers)

    def _auth(self):
        token = self.app.token
        if token is None:
            return
        got = self.headers.get("Authorization", "")
        if not got.startswith("Bearer ") or not hmac.compare_digest(got[7:].strip().encode(), token.encode()):
            raise ApiError(401, "unauthorized", "missing or invalid bearer token")

    def _body(self) -> bytes:
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ApiError(411, "length_required", "Content-Length header required") from None
        if n > self.app.max_upload_bytes:
            raise ApiError(413, "payload_too_large", f"upload is {n} bytes; limit is {self.app.max_upload_bytes}")
        return self.rfile.read(n)

    def _dispatch(self, method: str):
        try:
            path = urlsplit(self.path).path.rstrip("/")
            parts = [p for p in path.split("/") if p]
            if parts[:1] != ["v1"]:
                raise ApiError(404, "not_found", f"no route {path!r}; this is an image-to-3D API v1 server")
            rest = parts[1:]
            if rest == ["health"] and method == "GET":
                return self._json(200, {"ok": True, "api_version": API_VERSION})
            self._auth()
            if rest == ["info"] and method == "GET":
                return self._json(200, self.app.info())
            if rest == ["jobs"] and method == "POST":
                return self._create_job()
            if len(rest) >= 2 and rest[0] == "jobs":
                job_id = rest[1]
                if len(rest) == 2 and method == "GET":
                    return self._json(200, self.app.get(job_id).public())
                if len(rest) == 2 and method == "DELETE":
                    return self._json(200, self.app.delete(job_id))
                if len(rest) == 3 and rest[2] == "result" and method == "GET":
                    job = self._finished(job_id)
                    return self._file(job, job.result.primary)
                if len(rest) == 4 and rest[2] == "files" and method == "GET":
                    return self._file(self._finished(job_id), rest[3])
            raise ApiError(404 if method == "GET" else 405, "not_found" if method == "GET" else "method_not_allowed",
                           f"{method} {path} is not part of the API")
        except ApiError as err:
            self._error(err)
        except Exception as exc:  # pragma: no cover - last resort
            traceback.print_exc()
            self._error(ApiError(500, "internal", f"{type(exc).__name__}: {exc}"))

    def _finished(self, job_id: str) -> Job:
        job = self.app.get(job_id)
        if job.state == "failed":
            raise ApiError(409, "job_failed", job.error["message"] if job.error else "job failed")
        if job.state != "succeeded":
            raise ApiError(409, "not_ready", f"job is {job.state}")
        return job

    def _file(self, job: Job, name: str):
        if name not in job.result.files:
            raise ApiError(404, "not_found", f"job has no file {name!r}; have {sorted(job.result.files)}")
        data, media = job.result.files[name]
        self._send(200, data, media, {
            "Content-Disposition": f'attachment; filename="{job.id}-{name}"',
            "X-Content-SHA256": hashlib.sha256(data).hexdigest(),
        })

    def _create_job(self):
        ctype = self.headers.get("Content-Type", "")
        if not ctype.startswith("multipart/form-data"):
            raise ApiError(415, "unsupported_media_type", "POST /v1/jobs takes multipart/form-data")
        parts = parse_multipart(ctype, self._body())
        raw_opts: dict = {}
        if "options" in parts:
            try:
                raw_opts = json.loads(parts["options"][0].decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError) as exc:
                raise ApiError(400, "bad_request", f"options is not valid JSON: {exc}") from exc
        options = validate_options(raw_opts, self.app.engine)
        rgb, mask, inputs = decode_inputs(parts, options, self.app)
        job = self.app.submit(rgb, mask, options, inputs)
        self._json(202, {"job_id": job.id, "state": job.state, "status_url": f"/v1/jobs/{job.id}"},
                   {"Location": f"/v1/jobs/{job.id}"})

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")


def make_server(engine: Engine, host: str = "127.0.0.1", port: int = 8765, token: str | None = None,
                quiet: bool = False, **app_kwargs) -> ThreadingHTTPServer:
    """Build (but do not start) a server. ``port=0`` picks a free port.

    ``httpd.app`` is the :class:`App`; call ``httpd.shutdown(); httpd.app.stop()``
    to stop a server started with ``httpd.serve_forever()`` in a thread.
    """
    app = App(engine, token=token, **app_kwargs)
    handler = type("BoundHandler", (Handler,), {"app": app})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    httpd.app = app  # type: ignore[attr-defined]
    httpd.quiet = quiet  # type: ignore[attr-defined]
    return httpd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", choices=["mock", "sam3d"], default="mock")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (use 0.0.0.0 to expose; then set --token)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("SAM3D_SERVER_TOKEN"),
                    help="require 'Authorization: Bearer <token>' (default: $SAM3D_SERVER_TOKEN)")
    ap.add_argument("--max-image-px", type=int, default=4096)
    ap.add_argument("--max-upload-mb", type=float, default=64)
    ap.add_argument("--job-ttl-s", type=float, default=3600)
    ap.add_argument("--sam3d-repo", default=os.environ.get("SAM3D_REPO", "."),
                    help="path to your clone of facebookresearch/sam-3d-objects")
    ap.add_argument("--sam3d-config", default="checkpoints/hf/pipeline.yaml",
                    help="pipeline.yaml, relative to --sam3d-repo unless absolute")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (slow warm-up)")
    ap.add_argument("--metric-depth", action="store_true",
                    help="assert the configured depth model outputs metres (sets scale_known for frame=camera)")
    ap.add_argument("--preload", action="store_true", help="load weights at startup instead of on first job")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.engine == "mock":
        engine: Engine = MockEngine()
    else:
        engine = Sam3dEngine(args.sam3d_repo, args.sam3d_config, compile=args.compile, metric_depth=args.metric_depth)
        if args.preload:
            engine.load()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        print("WARNING: listening on a non-loopback address without --token; anyone who can reach "
              "this port can submit jobs.", file=sys.stderr)
    httpd = make_server(engine, args.host, args.port, args.token, quiet=args.quiet,
                        max_image_px=args.max_image_px, max_upload_mb=args.max_upload_mb, job_ttl_s=args.job_ttl_s)
    host, port = httpd.server_address[:2]
    print(f"{SERVER_NAME} {SERVER_VERSION}: engine={engine.name} listening on http://{host}:{port}/v1 "
          f"(auth {'on' if args.token else 'off'})", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        httpd.app.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
