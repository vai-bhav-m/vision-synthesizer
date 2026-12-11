"""Dataset spec: a backend-neutral description of what to generate.

The spec says *what* the dataset should contain (objects, clutter, workspace,
cameras, lighting, labels). It never says *how* a particular simulator builds
it, so the same spec can be rendered by Blender today and other backends later.

Coordinate frame: right-handed, Z up, metres. The workspace surface is z = 0
and the workspace is centred on the origin.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

from . import starter_pack

PRIMITIVE_SHAPES = ("box", "cylinder", "sphere", "cone", "capsule", "torus")
PrimitiveShape = Literal["box", "cylinder", "sphere", "cone", "capsule", "torus"]
MESH_SUFFIXES = (".glb", ".gltf", ".obj", ".stl", ".ply", ".off")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".hdr")
HDRI_SUFFIXES = (".hdr", ".exr")
STARTER = "@starter"  # texture_dir / hdri_dir keyword: the free CC0 starter pack


# ---------------------------------------------------------------- range types
def _to_pair(v: Any) -> Any:
    """Accept a scalar (fixed value) or a [min, max] pair."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (v, v)
    return v


def _check_order(v: tuple) -> tuple:
    if v[0] > v[1]:
        raise ValueError(f"range min {v[0]} is greater than max {v[1]}")
    return v


FloatRange = Annotated[
    tuple[float, float], BeforeValidator(_to_pair), AfterValidator(_check_order)
]
IntRange = Annotated[
    tuple[int, int], BeforeValidator(_to_pair), AfterValidator(_check_order)
]
Vec3 = tuple[float, float, float]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------- objects
class PrimitiveSource(_Base):
    primitive: PrimitiveShape = Field(description="Built-in shape.")


class FileSource(_Base):
    file: Path = Field(description="Mesh file (.glb .gltf .obj .stl .ply .off).")
    up_axis: Literal["y", "z"] | None = Field(
        None,
        description="Up axis of the file. Default: y for glTF/OBJ, z for STL/PLY/OFF.",
    )
    unit_scale: float = Field(
        1.0, gt=0, description="Multiply file units by this to get metres (mm: 0.001)."
    )


Source = Union[PrimitiveSource, FileSource]


class MaterialRange(_Base):
    """A random material per instance, drawn from these ranges.

    Narrow ranges describe a real material family, e.g. grey-white plastic:
    ``{saturation: [0, 0.08], value: [0.55, 0.9], roughness: [0.3, 0.8]}``.
    """

    hue: FloatRange = Field((0.0, 1.0), description="Colour hue, 0-1 (0 = red, 0.33 = green, 0.67 = blue).")
    saturation: FloatRange = Field((0.0, 1.0), description="0 = grey, 1 = fully saturated.")
    value: FloatRange = Field((0.1, 0.95), description="Brightness, 0 = black, 1 = white.")
    roughness: FloatRange = (0.15, 0.9)
    metallic: FloatRange = (0.0, 0.0)


class ObjectSpec(_Base):
    """An object of interest: it gets labels."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$", description="Unique asset name.")
    category: str = Field(description="Class label written to the annotations.")
    source: Source
    count: IntRange = Field((1, 1), description="Instances per frame [min, max].")
    size: FloatRange | None = Field(
        None,
        description="Longest dimension in metres [min, max]. None keeps the file's size.",
    )
    material: Literal["keep", "random"] | MaterialRange | Annotated[
        list[Literal["keep", "random"] | MaterialRange], Field(min_length=1)
    ] = Field(
        "keep",
        description="keep = the asset's own materials; random = any colour; or ranges "
        "(hue, saturation, value, roughness, metallic) for a material family; or a list of "
        "these, one picked at random per instance (e.g. [random, {saturation: [0, 0.08]}]).",
    )

    @model_validator(mode="after")
    def _primitive_needs_size(self) -> "ObjectSpec":
        if isinstance(self.source, PrimitiveSource) and self.size is None:
            self.size = (0.05, 0.1)
        return self


class DistractorSpec(_Base):
    """Clutter: unlabelled objects that occlude and confuse."""

    count: IntRange = (0, 0)
    primitives: list[PrimitiveShape] = Field(default_factory=lambda: list(PRIMITIVE_SHAPES))
    asset_dir: Path | None = Field(None, description="Folder of extra clutter meshes.")
    asset_up_axis: Literal["y", "z"] | None = None
    asset_unit_scale: float = Field(1.0, gt=0)
    size: FloatRange = (0.03, 0.15)
    aspect_jitter: float = Field(
        0.4, ge=0, lt=1, description="Per-axis scale jitter for primitives (0 = none)."
    )


# ----------------------------------------------------------------- workspace
class BinSpec(_Base):
    inner_size: tuple[float, float] = Field((0.4, 0.3), description="Inner x, y in metres.")
    wall_height: float = 0.12
    wall_thickness: float = 0.01


class SurfaceSpec(_Base):
    texture_dir: Path | None = Field(
        None, description="Images for the table surface; '@starter' = free CC0 pack (`synth assets fetch`)."
    )
    color_value: FloatRange = Field((0.15, 0.9), description="Brightness of random colours.")
    tile_size: FloatRange = Field((0.3, 1.5), description="Texture tile size in metres.")
    roughness: FloatRange = (0.3, 0.9)


class WorkspaceSpec(_Base):
    type: Literal["table", "bin"] = "table"
    spawn_area: tuple[float, float] = Field(
        (0.4, 0.3), description="Area (x, y metres) objects are dropped into on a table."
    )
    bin: BinSpec = Field(default_factory=BinSpec)
    surface: SurfaceSpec = Field(default_factory=SurfaceSpec)


class PhysicsSpec(_Base):
    mode: Literal["drop", "place"] = Field(
        "drop",
        description="drop = simulate objects falling and settling (MuJoCo); "
        "place = non-overlapping placement without simulation.",
    )
    settle_time_s: float = Field(2.0, gt=0)
    drop_height: FloatRange = (0.05, 0.3)
    collision: Literal["auto", "hull", "decompose"] = Field(
        "auto",
        description="Collision shape of meshes in drop mode. hull = one convex hull (fast, "
        "but hollow or concave parts cannot nest or interlock); decompose = convex "
        "decomposition with CoACD (pip install coacd); auto = decompose concave meshes "
        "when CoACD is installed, otherwise hull.",
    )
    max_convex_parts: int = Field(
        16, ge=1, le=128, description="Upper bound on convex parts per mesh when decomposing."
    )


# ------------------------------------------------------------------- cameras
class Intrinsics(_Base):
    fx: float
    fy: float
    cx: float
    cy: float


class _CameraBase(_Base):
    name: str
    resolution: tuple[int, int] | None = Field(
        None, description="Width, height. Default: render.resolution."
    )
    fov_deg: FloatRange = Field((50.0, 60.0), description="Horizontal field of view.")
    intrinsics: Intrinsics | None = Field(
        None, description="Match a real camera exactly; overrides fov_deg."
    )


class FixedCamera(_CameraBase):
    """A camera mounted over the workspace (with small mounting jitter)."""

    type: Literal["fixed"] = "fixed"
    position: Vec3 = (0.0, -0.45, 0.75)
    look_at: Vec3 = (0.0, 0.0, 0.0)
    position_jitter: float = Field(0.03, ge=0, description="Metres, per axis.")
    look_at_jitter: float = Field(0.03, ge=0)
    roll_jitter_deg: float = Field(3.0, ge=0)


class WristCamera(_CameraBase):
    """A camera on the robot hand, approaching one object from above."""

    type: Literal["wrist"] = "wrist"
    distance: FloatRange = Field((0.15, 0.5), description="Camera-to-target metres.")
    approach_cone_deg: float = Field(
        40.0, ge=0, le=89, description="Max tilt of the approach from straight down."
    )
    target_jitter: float = Field(
        0.5, ge=0, description="Aim offset as a fraction of the target's size."
    )


Camera = Annotated[Union[FixedCamera, WristCamera], Field(discriminator="type")]


# ------------------------------------------------------------ light and look
class LightingSpec(_Base):
    count: IntRange = (1, 3)
    irradiance: FloatRange = Field(
        (0.5, 4.0),
        description="Total light reaching the workspace centre (W/m2). "
        "Each light's power is derived from it, so exposure no longer depends on light distance.",
    )
    distance: FloatRange = (0.8, 2.0)
    elevation_deg: FloatRange = (30.0, 85.0)
    size: FloatRange = Field((0.1, 1.0), description="Area-light edge length, metres.")
    temperature_k: FloatRange = (3000.0, 7000.0)


class EnvironmentSpec(_Base):
    hdri_dir: Path | None = Field(
        None, description="Folder of .hdr/.exr environment maps; '@starter' = free CC0 pack (`synth assets fetch`)."
    )
    strength: FloatRange = (0.05, 0.5)
    color_value: FloatRange = Field(
        (0.05, 0.35), description="Brightness of a plain background when no HDRI is used."
    )


class RenderSpec(_Base):
    resolution: tuple[int, int] = (640, 480)
    samples: int = Field(64, ge=1, description="Path-tracing samples per pixel.")
    denoise: bool = True
    device: Literal["auto", "cpu", "gpu"] = Field(
        "auto", description="auto = GPU if one is found, else CPU."
    )
    gpu_backend: Literal["auto", "OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"] = "auto"
    sensor_noise: FloatRange = Field(
        (0.0, 0.0),
        description="Gaussian pixel noise added after rendering, std in 8-bit grey levels "
        "[min, max] per image (real industrial cameras: about 1-3). 0 = clean renders.",
    )


class OutputSpec(_Base):
    formats: list[Literal["coco", "yolo", "bop"]] = Field(
        default_factory=lambda: ["coco", "yolo"],
        description="Label formats. bop = BOP 6D-pose format (train_pbr layout); needs a "
        "fixed size for every object so each has one model.",
    )
    min_visible_pixels: int = Field(
        50, ge=1, description="Instances with fewer visible pixels get no annotation."
    )
    min_visible_objects: int = Field(
        1, ge=0, description="Resample a frame until this many targets are in view."
    )


PerViewItem = Literal["lighting", "environment", "surface", "materials"]


class RandomizationSpec(_Base):
    """What changes per scene and what changes per view.

    A *scene* is one physics simulation: which objects, where they settled.
    Each scene is rendered ``views_per_scene`` times; cameras are re-sampled
    for every view, plus whatever ``per_view`` lists. Everything else stays
    fixed for the scene. Simulating once and rendering many views is much
    faster and is how BOP-style datasets are made.
    """

    views_per_scene: int = Field(
        1, ge=1, le=1000, description="Frames rendered from each physics scene (1 = new scene every frame)."
    )
    per_view: list[PerViewItem] = Field(
        default_factory=lambda: ["lighting", "environment"],
        description="Re-sampled for every view (cameras always are); the rest is per scene.",
    )


# ---------------------------------------------------------------- top level
class DatasetSpec(_Base):
    version: Literal[1] = 1
    name: str
    seed: int = 0
    num_frames: int = Field(ge=1, description="Frames to generate; each camera renders each frame.")
    output_dir: Path = Field(None, description="Where to write the dataset. Default: datasets/<name>.")  # type: ignore[assignment]
    backend: str = Field("blender", description="Renderer backend.")
    objects: list[ObjectSpec] = Field(min_length=1)
    distractors: DistractorSpec = Field(default_factory=DistractorSpec)
    workspace: WorkspaceSpec = Field(default_factory=WorkspaceSpec)
    physics: PhysicsSpec = Field(default_factory=PhysicsSpec)
    cameras: list[Camera] = Field(default_factory=lambda: [FixedCamera(name="overhead")])
    lighting: LightingSpec = Field(default_factory=LightingSpec)
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    randomization: RandomizationSpec = Field(default_factory=RandomizationSpec)
    render: RenderSpec = Field(default_factory=RenderSpec)
    output: OutputSpec = Field(default_factory=OutputSpec)

    @model_validator(mode="after")
    def _check(self) -> "DatasetSpec":
        if self.output_dir is None:
            self.output_dir = Path("datasets") / self.name
        names = [o.name for o in self.objects]
        if len(set(names)) != len(names):
            raise ValueError("object names must be unique")
        for c in self.cameras:
            if c.intrinsics is not None and c.resolution is None:
                raise ValueError(f"camera '{c.name}': set resolution when giving intrinsics")
        cams = [c.name for c in self.cameras]
        if len(set(cams)) != len(cams) or not cams:
            raise ValueError("camera names must be unique and at least one camera is needed")
        if "bop" in self.output.formats:
            loose = [o.name for o in self.objects if o.size is not None and o.size[0] != o.size[1]]
            if loose:
                raise ValueError(
                    "BOP output needs one fixed-size model per object; give a single size "
                    f"(not a range) for: {', '.join(loose)}"
                )
        if sum(o.count[1] for o in self.objects) > 60000:
            raise ValueError("too many object instances per frame")
        return self

    def categories(self) -> list[str]:
        """Category names in first-seen order. COCO ids are index + 1."""
        out: list[str] = []
        for o in self.objects:
            if o.category not in out:
                out.append(o.category)
        return out

    def scene_view(self, frame: int) -> tuple[int, int]:
        """Frame index -> (scene index, view index within the scene)."""
        v = self.randomization.views_per_scene
        return frame // v, frame % v

    def camera_resolution(self, cam: FixedCamera | WristCamera) -> tuple[int, int]:
        return tuple(cam.resolution or self.render.resolution)  # type: ignore[return-value]


# -------------------------------------------------------------------- loading
def _resolve(base: Path, p: Path | None, starter: Path | None = None) -> Path | None:
    if p is None:
        return None
    if starter is not None and str(p) == STARTER:
        return starter
    p = p.expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def resolve_paths(spec: DatasetSpec, base: Path) -> DatasetSpec:
    """Make every relative path relative to ``base`` (the spec file's folder)."""
    spec.output_dir = _resolve(base, spec.output_dir)  # type: ignore[assignment]
    for o in spec.objects:
        if isinstance(o.source, FileSource):
            o.source.file = _resolve(base, o.source.file)  # type: ignore[assignment]
    spec.distractors.asset_dir = _resolve(base, spec.distractors.asset_dir)
    spec.workspace.surface.texture_dir = _resolve(
        base, spec.workspace.surface.texture_dir, starter_pack.textures_dir())
    spec.environment.hdri_dir = _resolve(base, spec.environment.hdri_dir, starter_pack.hdris_dir())
    return spec


def check_files(spec: DatasetSpec) -> list[str]:
    """Return problems with referenced files and folders (empty list = fine)."""
    problems = []
    for o in spec.objects:
        if isinstance(o.source, FileSource):
            f = o.source.file
            if not f.is_file():
                problems.append(f"object '{o.name}': file not found: {f}")
            elif f.suffix.lower() not in MESH_SUFFIXES:
                problems.append(f"object '{o.name}': unsupported format {f.suffix}")
    for label, d, suffixes in (
        ("distractors.asset_dir", spec.distractors.asset_dir, MESH_SUFFIXES),
        ("workspace.surface.texture_dir", spec.workspace.surface.texture_dir, IMAGE_SUFFIXES),
        ("environment.hdri_dir", spec.environment.hdri_dir, HDRI_SUFFIXES),
    ):
        if d is not None and not list_files(d, suffixes):
            hint = ""
            if d in (starter_pack.textures_dir(), starter_pack.hdris_dir()):
                hint = " (the free starter pack is not downloaded yet: run `synth assets fetch`)"
            problems.append(f"{label}: no {'/'.join(suffixes)} files in {d}{hint}")
    return problems


def list_files(folder: Path | None, suffixes: tuple[str, ...]) -> list[Path]:
    if folder is None or not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in suffixes)


def load_spec(path: str | Path) -> DatasetSpec:
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    spec = DatasetSpec.model_validate(data)
    return resolve_paths(spec, path.resolve().parent)


def json_schema() -> dict:
    return DatasetSpec.model_json_schema()
