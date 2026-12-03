"""Asset preparation: turn any input mesh into one canonical form.

Every asset (user meshes, built-in primitives, the bin) is converted once into
a glTF binary that all backends import, plus a small JSON with its size and
convex hull for the physics stage. Concave meshes can also get a convex
decomposition (CoACD) so hollow and hooked parts nest and interlock in a pile. Canonical frame: metres, Z up, origin at
the bounding-box centre. The .glb itself follows the glTF convention (Y up);
glTF importers (Blender, Omniverse, Unreal) convert it back to Z up.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .spec import (
    MESH_SUFFIXES,
    BinSpec,
    DatasetSpec,
    FileSource,
    PrimitiveSource,
    list_files,
)

# (x, y, z) in a Y-up file -> (x, -z, y) in our Z-up frame.
Y_UP_TO_Z_UP = np.array(
    [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float
)
Z_UP_TO_Y_UP = np.linalg.inv(Y_UP_TO_Z_UP)
MAX_HULL_VERTICES = 200
BIN_ASSET = "__bin"
_CACHE_VERSION = 1


@dataclass
class AssetInfo:
    name: str
    path: Path  # canonical .glb
    extents: np.ndarray  # (3,) full size along x, y, z in metres
    hull: np.ndarray  # (N, 3) convex-hull vertices, canonical frame
    parts: list[np.ndarray] | None = None  # convex decomposition (vertex sets), if any

    @property
    def longest(self) -> float:
        return float(self.extents.max())

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "path": str(self.path),
            "extents": self.extents.tolist(),
            "hull": self.hull.round(6).tolist(),
        }

    @classmethod
    def from_json(cls, d: dict) -> "AssetInfo":
        return cls(d["name"], Path(d["path"]), np.array(d["extents"]), np.array(d["hull"]))

    def load_mesh(self) -> trimesh.Trimesh:
        """The canonical mesh in the internal frame (Z up, metres, bbox-centred)."""
        mesh = _scene_mesh(trimesh.load(str(self.path), force="scene"))
        mesh.apply_transform(Y_UP_TO_Z_UP)
        return mesh


# ------------------------------------------------------------------ geometry
def primitive_mesh(shape: str) -> trimesh.Trimesh:
    """Built-in shape, centred, longest side 1 m."""
    c = trimesh.creation
    if shape == "box":
        m = c.box(extents=(1.0, 1.0, 1.0))
    elif shape == "cylinder":
        m = c.cylinder(radius=0.5, height=1.0, sections=48)
    elif shape == "sphere":
        m = c.icosphere(subdivisions=3, radius=0.5)
    elif shape == "cone":
        m = c.cone(radius=0.5, height=1.0, sections=48)
    elif shape == "capsule":
        m = c.capsule(height=0.6, radius=0.2, count=(24, 24))
    elif shape == "torus":
        m = c.torus(major_radius=0.35, minor_radius=0.12)
    else:
        raise ValueError(f"unknown primitive {shape!r}")
    m.apply_translation(-m.bounds.mean(axis=0))
    m.apply_scale(1.0 / m.extents.max())
    return m


def bin_boxes(b: BinSpec) -> list[tuple[np.ndarray, np.ndarray]]:
    """The bin as (centre, full extents) boxes, world frame, sitting on z = 0."""
    ix, iy = b.inner_size
    t, h = b.wall_thickness, b.wall_height
    return [
        (np.array([0, 0, t / 2]), np.array([ix + 2 * t, iy + 2 * t, t])),
        (np.array([0, iy / 2 + t / 2, h / 2]), np.array([ix + 2 * t, t, h])),
        (np.array([0, -iy / 2 - t / 2, h / 2]), np.array([ix + 2 * t, t, h])),
        (np.array([ix / 2 + t / 2, 0, h / 2]), np.array([t, iy, h])),
        (np.array([-ix / 2 - t / 2, 0, h / 2]), np.array([t, iy, h])),
    ]


def bin_mesh(b: BinSpec) -> trimesh.Trimesh:
    parts = []
    for centre, ext in bin_boxes(b):
        m = trimesh.creation.box(extents=ext)
        m.apply_translation(centre)
        parts.append(m)
    m = trimesh.util.concatenate(parts)
    m.apply_translation(-m.bounds.mean(axis=0))
    return m


def _scene_mesh(scene: trimesh.Scene) -> trimesh.Trimesh:
    if hasattr(scene, "to_mesh"):
        return scene.to_mesh()
    return scene.dump(concatenate=True)


def _hull(vertices: np.ndarray, extents: np.ndarray) -> np.ndarray:
    try:
        hull = trimesh.convex.convex_hull(vertices).vertices
    except Exception:  # flat or degenerate mesh: use the bounding box
        hull = np.array(np.meshgrid(*[[-e / 2, e / 2] for e in extents])).T.reshape(-1, 3)
    if len(hull) > MAX_HULL_VERTICES:
        idx = np.random.default_rng(0).choice(len(hull), MAX_HULL_VERTICES, replace=False)
        hull = hull[idx]
    return np.asarray(hull, dtype=float)


# ------------------------------------------------------------------- caching
def _key(*parts: object) -> str:
    return hashlib.sha1(json.dumps([_CACHE_VERSION, *map(str, parts)]).encode()).hexdigest()


def _write(name: str, scene: trimesh.Scene, cache: Path, key: str) -> AssetInfo:
    mesh = _scene_mesh(scene)
    extents = np.asarray(mesh.extents, dtype=float)
    info = AssetInfo(name, cache / f"{name}.glb", extents, _hull(mesh.vertices, extents))
    export = scene.copy()
    export.apply_transform(Z_UP_TO_Y_UP)
    info.path.write_bytes(export.export(file_type="glb"))
    (cache / f"{name}.json").write_text(json.dumps({"key": key, **info.to_json()}))
    return info


def _cached(name: str, cache: Path, key: str) -> AssetInfo | None:
    meta = cache / f"{name}.json"
    if meta.is_file() and (cache / f"{name}.glb").is_file():
        d = json.loads(meta.read_text())
        if d.get("key") == key:
            return AssetInfo.from_json(d)
    return None


def prepare_file(name: str, path: Path, up_axis: str | None, unit_scale: float, cache: Path) -> AssetInfo:
    suffix = path.suffix.lower()
    if suffix not in MESH_SUFFIXES:
        raise ValueError(f"{path}: unsupported mesh format {suffix}")
    up = up_axis or ("y" if suffix in (".glb", ".gltf", ".obj") else "z")
    key = _key(path.resolve(), path.stat().st_mtime_ns, up, unit_scale)
    if (hit := _cached(name, cache, key)) is not None:
        return hit
    scene = trimesh.load(str(path), force="scene")
    if not scene.geometry:
        raise ValueError(f"{path}: no mesh geometry found")
    if up == "y":
        scene.apply_transform(Y_UP_TO_Z_UP)
    if unit_scale != 1.0:
        scene.apply_scale(unit_scale)
    scene.apply_translation(-scene.bounds.mean(axis=0))
    return _write(name, scene, cache, key)


def prepare_mesh(name: str, mesh: trimesh.Trimesh, cache: Path, key_parts: tuple) -> AssetInfo:
    key = _key(*key_parts)
    if (hit := _cached(name, cache, key)) is not None:
        return hit
    return _write(name, trimesh.Scene(mesh), cache, key)


# ------------------------------------------------------ convex decomposition
CONCAVITY_THRESHOLD = 0.05  # CoACD concavity tolerance, relative to the mesh size
_MIN_PART_VOLUME = 1e-4  # parts smaller than this fraction of the hull are dropped


def coacd_available() -> bool:
    try:
        import coacd  # noqa: F401
    except ImportError:
        return False
    return True


def is_concave(mesh: trimesh.Trimesh, tolerance: float = 0.1) -> bool:
    """True if the convex hull is noticeably bigger than the mesh (or the mesh
    isn't watertight, so we can't tell and decomposition is the safe choice)."""
    if not mesh.is_watertight or mesh.volume <= 0:
        return True
    return mesh.convex_hull.volume > mesh.volume * (1 + tolerance)


def decompose(mesh: trimesh.Trimesh, max_parts: int, seed: int = 0) -> list[np.ndarray]:
    """Convex parts (as vertex arrays) of a mesh with CoACD."""
    import coacd

    coacd.set_log_level("error")
    result = coacd.run_coacd(
        coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)),
        threshold=CONCAVITY_THRESHOLD, max_convex_hull=max_parts, seed=seed,
    )
    hull_volume = max(float(mesh.convex_hull.volume), 1e-12)
    parts = []
    for verts, _faces in result:
        verts = np.asarray(verts, float)
        try:
            part = trimesh.convex.convex_hull(verts)
        except Exception:
            continue
        if part.volume >= hull_volume * _MIN_PART_VOLUME:
            parts.append(_hull(part.vertices, part.extents))
    return parts


def collision_parts(info: AssetInfo, mode: str, max_parts: int, cache: Path) -> list[np.ndarray] | None:
    """Decide and compute the collision decomposition of one asset (cached)."""
    if mode == "hull":
        return None
    if not coacd_available():
        if mode == "decompose":
            raise RuntimeError(
                "physics.collision is 'decompose' but CoACD is not installed: pip install coacd"
            )
        return None
    meta = json.loads((cache / f"{info.name}.json").read_text())
    key = _key(meta.get("key"), mode, max_parts, CONCAVITY_THRESHOLD)
    sidecar = cache / f"{info.name}.parts.json"
    if sidecar.is_file():
        d = json.loads(sidecar.read_text())
        if d.get("key") == key:
            return [np.array(p) for p in d["parts"]] or None
    t0 = time.monotonic()
    mesh = info.load_mesh()
    parts: list[np.ndarray] = []
    if mode == "decompose" or is_concave(mesh):
        parts = decompose(mesh, max_parts)
        if len(parts) < 2:  # nothing gained over the hull
            parts = []
    parts = [p.round(6) for p in parts]  # identical whether computed or read from the cache
    sidecar.write_text(json.dumps({  # seconds: lets time estimates count a cold cache
        "key": key, "seconds": round(time.monotonic() - t0, 2), "parts": [p.tolist() for p in parts],
    }))
    return parts or None


# --------------------------------------------------------------- entry point
@dataclass
class AssetSet:
    targets: dict[str, AssetInfo]  # by ObjectSpec.name
    distractors: list[AssetInfo]
    bin: AssetInfo | None

    def all(self) -> list[AssetInfo]:
        out = [*self.targets.values(), *self.distractors]
        return out + ([self.bin] if self.bin else [])


def prepare_assets(spec: DatasetSpec, cache: Path) -> AssetSet:
    cache.mkdir(parents=True, exist_ok=True)
    targets: dict[str, AssetInfo] = {}
    for o in spec.objects:
        if isinstance(o.source, PrimitiveSource):
            shape = o.source.primitive
            targets[o.name] = prepare_mesh(o.name, primitive_mesh(shape), cache, ("prim", shape))
        else:
            assert isinstance(o.source, FileSource)
            s = o.source
            targets[o.name] = prepare_file(o.name, s.file, s.up_axis, s.unit_scale, cache)

    d = spec.distractors
    # A distractor with the same shape as a target would be an unlabelled
    # look-alike, which teaches the model to miss real targets.
    target_shapes = {o.source.primitive for o in spec.objects if isinstance(o.source, PrimitiveSource)}
    distractors = [
        prepare_mesh(f"__prim_{shape}", primitive_mesh(shape), cache, ("prim", shape))
        for shape in d.primitives
        if shape not in target_shapes
    ]
    for i, f in enumerate(list_files(d.asset_dir, MESH_SUFFIXES)):
        stem = "".join(ch if ch.isalnum() else "_" for ch in f.stem)
        distractors.append(
            prepare_file(f"__clutter_{i}_{stem}", f, d.asset_up_axis, d.asset_unit_scale, cache)
        )

    bin_info = None
    if spec.workspace.type == "bin":
        b = spec.workspace.bin
        bin_info = prepare_mesh(BIN_ASSET, bin_mesh(b), cache, ("bin", b.model_dump_json()))

    ph = spec.physics
    if ph.mode == "drop":  # placement mode never simulates contacts
        for info in [*targets.values(), *distractors]:
            info.parts = collision_parts(info, ph.collision, ph.max_convex_parts, cache)
    return AssetSet(targets, distractors, bin_info)
