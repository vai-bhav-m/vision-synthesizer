"""Per-frame scene layouts: the contract between the engine and every backend.

``sample_frame`` turns the spec into a fully specified frame description:
which assets go where (after physics), their materials, the lights, the
environment and every camera's intrinsics and pose. A backend only has to
render that description; it never makes random choices itself. Frames are
seeded by (spec seed, frame index), so any frame can be regenerated alone.
"""

from __future__ import annotations

import colorsys
import math
import warnings
from pathlib import Path

import numpy as np

from . import physics
from .assets import AssetInfo, AssetSet, bin_boxes
from .geometry import (
    intrinsics_from_fov,
    kelvin_to_rgb,
    look_at,
    pose,
    project,
    quat_to_mat,
    random_quat,
    yaw_quat,
)
from .spec import (
    HDRI_SUFFIXES,
    IMAGE_SUFFIXES,
    DatasetSpec,
    FixedCamera,
    WristCamera,
    list_files,
)

MAX_FRAME_TRIES = 10
MAX_CAMERA_TRIES = 20


def _u(rng: np.random.Generator, r) -> float:
    return float(rng.uniform(r[0], r[1]))


def _i(rng: np.random.Generator, r) -> int:
    return int(rng.integers(r[0], r[1] + 1))


def _random_color(rng, value_range, max_sat: float = 1.0) -> list[float]:
    rgb = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0, max_sat), _u(rng, value_range))
    return [round(c, 4) for c in rgb]


def _random_material(rng) -> dict:
    return {
        "mode": "random",
        "base_color": _random_color(rng, (0.1, 0.95)),
        "roughness": round(_u(rng, (0.15, 0.9)), 3),
        "metallic": round(float(rng.choice([0.0, 0.0, 0.0, _u(rng, (0.5, 1.0))])), 3),
    }


class LayoutSampler:
    def __init__(self, spec: DatasetSpec, assets: AssetSet):
        self.spec = spec
        self.assets = assets
        self.categories = spec.categories()
        self.textures = [str(p) for p in list_files(spec.workspace.surface.texture_dir, IMAGE_SUFFIXES)]
        self.hdris = [str(p) for p in list_files(spec.environment.hdri_dir, HDRI_SUFFIXES)]
        self.use_physics = spec.physics.mode == "drop" and physics.available()
        if spec.physics.mode == "drop" and not physics.available():
            warnings.warn("MuJoCo not installed; using physics.mode=place instead")
        ws = spec.workspace
        if ws.type == "bin":
            t = ws.bin.wall_thickness
            self.surface_z = t
            self.spawn_area = np.array(ws.bin.inner_size, dtype=float)
            # Physics only: thicken the floor downwards so small, fast objects
            # cannot tunnel through a thin bin bottom.
            (floor_c, floor_e), *walls = bin_boxes(ws.bin)
            floor = (floor_c - [0, 0, 0.05], floor_e + [0, 0, 0.1])
            self.static_boxes = [floor, *walls]
        else:
            self.surface_z = 0.0
            self.spawn_area = np.array(ws.spawn_area, dtype=float)
            self.static_boxes = []

    # ---------------------------------------------------------------- objects
    def _sample_objects(self, rng) -> list[dict]:
        objs: list[dict] = []
        next_id = 1
        for o in self.spec.objects:
            info = self.assets.targets[o.name]
            for _ in range(_i(rng, o.count)):
                s = 1.0 if o.size is None else _u(rng, o.size) / info.longest
                objs.append({
                    "instance_id": next_id,
                    "asset": info.name,
                    "category": o.category,
                    "scale": [s, s, s],
                    "material": _random_material(rng) if o.material == "random" else {"mode": "keep"},
                    "_info": info,
                })
                next_id += 1
        d = self.spec.distractors
        if self.assets.distractors:
            for _ in range(_i(rng, d.count)):
                info: AssetInfo = self.assets.distractors[rng.integers(len(self.assets.distractors))]
                s = _u(rng, d.size) / info.longest
                scale = np.full(3, s)
                if info.name.startswith("__prim_"):
                    scale *= rng.uniform(1 - d.aspect_jitter, 1 + d.aspect_jitter, 3)
                objs.append({
                    "instance_id": 0,
                    "asset": info.name,
                    "category": None,
                    "scale": scale.round(6).tolist(),
                    "material": _random_material(rng),
                    "_info": info,
                })
        return objs

    def _spawn_xy(self, rng, radius: float) -> np.ndarray:
        half = np.maximum(self.spawn_area / 2 - radius, 0.0)
        return rng.uniform(-half, half)

    def _drop(self, rng, objs: list[dict]) -> None:
        bodies, z = [], self.surface_z + _u(rng, self.spec.physics.drop_height)
        for o in objs:
            hull = o["_info"].hull * np.asarray(o["scale"])
            radius = float(np.linalg.norm(hull, axis=1).max())
            z += radius
            pos = np.array([*self._spawn_xy(rng, radius), z])
            z += radius + 0.005
            bodies.append(physics.Body(hull, pos, random_quat(rng)))
        settled = physics.settle(bodies, self.static_boxes, self.spec.physics.settle_time_s)
        keep = []
        for o, (p, q) in zip(objs, settled):
            o["pose"] = pose(quat_to_mat(q), p)
            if self.spec.workspace.type == "bin":
                # objects that bounced over the walls would lie outside the bin
                ix, iy = self.spawn_area
                if abs(p[0]) > ix / 2 or abs(p[1]) > iy / 2 or p[2] < self.surface_z:
                    continue
            keep.append(o)
        objs[:] = keep

    def _place(self, rng, objs: list[dict]) -> None:
        """Non-overlapping upright placement (no simulation)."""
        placed: list[tuple[np.ndarray, float]] = []
        keep = []
        for o in objs:
            hull = o["_info"].hull * np.asarray(o["scale"])
            for _ in range(30):
                R = quat_to_mat(yaw_quat(rng.uniform(0, 2 * math.pi)))
                pts = hull @ R.T
                r = float(np.linalg.norm(pts[:, :2], axis=1).max())
                xy = self._spawn_xy(rng, r)
                if all(np.linalg.norm(xy - pxy) >= r + pr for pxy, pr in placed):
                    placed.append((xy, r))
                    o["pose"] = pose(R, np.array([*xy, self.surface_z - pts[:, 2].min()]))
                    keep.append(o)
                    break
        objs[:] = keep

    # ---------------------------------------------------------------- cameras
    def _intrinsics(self, rng, cam, width: int, height: int) -> np.ndarray:
        if cam.intrinsics is not None:
            k = cam.intrinsics
            return np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1.0]])
        return intrinsics_from_fov(_u(rng, cam.fov_deg), width, height)

    def _camera_pose(self, rng, cam, objs: list[dict]) -> np.ndarray:
        if isinstance(cam, FixedCamera):
            eye = np.array(cam.position) + rng.uniform(-1, 1, 3) * cam.position_jitter
            target = np.array(cam.look_at) + rng.uniform(-1, 1, 3) * cam.look_at_jitter
            return look_at(eye, target, math.radians(rng.uniform(-1, 1) * cam.roll_jitter_deg))
        assert isinstance(cam, WristCamera)
        candidates = [o for o in objs if o["instance_id"]] or objs
        if candidates:
            o = candidates[rng.integers(len(candidates))]
            size = o["_info"].extents * np.asarray(o["scale"])
            aim = o["pose"][:3, 3] + rng.uniform(-0.5, 0.5, 3) * size * cam.target_jitter
        else:
            aim = np.array([0.0, 0.0, self.surface_z])
        cos_t = rng.uniform(math.cos(math.radians(cam.approach_cone_deg)), 1.0)
        sin_t, phi = math.sqrt(1 - cos_t**2), rng.uniform(0, 2 * math.pi)
        forward = np.array([sin_t * math.cos(phi), sin_t * math.sin(phi), -cos_t])
        eye = aim - forward * _u(rng, cam.distance)
        return look_at(eye, aim, rng.uniform(0, 2 * math.pi))

    def _targets_in_view(self, K, c2w, width, height, objs) -> int:
        pts = [o["pose"][:3, 3] for o in objs if o["instance_id"]]
        if not pts:
            return 0
        uv, z = project(K, c2w, np.array(pts))
        inside = (z > 0.01) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        return int(inside.sum())

    def _sample_cameras(self, rng, objs) -> list[dict] | None:
        n_targets = sum(1 for o in objs if o["instance_id"])
        need = min(self.spec.output.min_visible_objects, n_targets)
        cams = []
        for cam in self.spec.cameras:
            w, h = self.spec.camera_resolution(cam)
            K = self._intrinsics(rng, cam, w, h)
            for _ in range(MAX_CAMERA_TRIES):
                c2w = self._camera_pose(rng, cam, objs)
                if self._targets_in_view(K, c2w, w, h, objs) >= need:
                    break
            else:
                return None
            cams.append({"name": cam.name, "resolution": [w, h], "K": K.round(6).tolist(),
                         "cam2world": c2w.round(8).tolist()})
        return cams

    # ------------------------------------------------------------ look & feel
    def _lights(self, rng) -> list[dict]:
        L = self.spec.lighting
        n = _i(rng, L.count)
        if n == 0:
            return []
        shares = rng.dirichlet(np.ones(n)) * _u(rng, L.irradiance)
        out = []
        for share in shares:
            d, el, az = _u(rng, L.distance), math.radians(_u(rng, L.elevation_deg)), rng.uniform(0, 2 * math.pi)
            pos = np.array([d * math.cos(el) * math.cos(az), d * math.cos(el) * math.sin(az), d * math.sin(el)])
            out.append({
                "type": "area",
                "position": pos.round(5).tolist(),
                "target": (rng.uniform(-0.1, 0.1, 3) * [1, 1, 0]).round(5).tolist(),
                # a small area light gives irradiance ~ P / (pi d^2) on its axis
                "power_w": round(float(share) * math.pi * d * d, 3),
                "size": round(_u(rng, L.size), 4),
                "color": kelvin_to_rgb(_u(rng, L.temperature_k)),
            })
        return out

    def _environment(self, rng) -> dict:
        E = self.spec.environment
        return {
            "hdri": str(self.hdris[rng.integers(len(self.hdris))]) if self.hdris else None,
            "strength": round(_u(rng, E.strength), 4),
            "rotation_deg": round(rng.uniform(0, 360), 2),
            "color": _random_color(rng, E.color_value, max_sat=0.3),
        }

    def _surface(self, rng) -> dict:
        S = self.spec.workspace.surface
        use_tex = bool(self.textures) and rng.random() < 0.8
        return {
            "texture": str(self.textures[rng.integers(len(self.textures))]) if use_tex else None,
            "color": _random_color(rng, S.color_value, max_sat=0.6),
            "tile_size": round(_u(rng, S.tile_size), 4),
            "roughness": round(_u(rng, S.roughness), 3),
        }

    # ------------------------------------------------------------------ frame
    def sample_frame(self, index: int) -> dict:
        rng = np.random.default_rng([self.spec.seed, index])
        for _ in range(MAX_FRAME_TRIES):
            objs = self._sample_objects(rng)
            (self._drop if self.use_physics else self._place)(rng, objs)
            cams = self._sample_cameras(rng, objs)
            if cams is not None:
                break
        else:
            raise RuntimeError(
                f"frame {index}: could not get {self.spec.output.min_visible_objects} target(s) "
                "in view; check camera position/look_at and the spawn area"
            )
        if self.assets.bin is not None:
            h = self.assets.bin.extents[2]
            objs.append({
                "instance_id": 0, "asset": self.assets.bin.name, "category": None,
                "scale": [1.0, 1.0, 1.0], "pose": pose(np.eye(3), np.array([0, 0, h / 2])),
                "material": _random_material(rng),
            })
        for o in objs:
            o.pop("_info", None)
            o["pose"] = np.asarray(o["pose"]).round(8).tolist()
        return {
            "index": index,
            "objects": objs,
            "cameras": cams,
            "lights": self._lights(rng),
            "environment": self._environment(rng),
            "surface": self._surface(rng),
        }


def asset_paths(assets: AssetSet) -> dict[str, str]:
    return {a.name: str(Path(a.path)) for a in assets.all()}
