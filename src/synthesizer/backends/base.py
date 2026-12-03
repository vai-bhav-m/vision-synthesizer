"""The interface every render backend implements.

A backend receives a :class:`RenderJob`: canonical assets (glTF, Z up, metres)
and a list of frame layouts (see ``synthesizer.layout``). For every frame and
camera it must write two files at the paths given in the job:

* ``image`` - the RGB render as an 8-bit PNG.
* ``raw``   - a NumPy ``.npz`` with two HxW arrays:
    - ``ids``   uint16, the layout ``instance_id`` visible at each pixel
                (0 = background or an unlabelled object), no anti-aliasing;
    - ``depth`` float32, distance along the camera's viewing axis in metres
                (0 = nothing hit).

Everything else (masks, COCO, YOLO, statistics) is derived from those files by
shared writers, so a new backend only has to implement rendering.

Backends should report progress by calling ``on_event`` with dicts such as
``{"type": "image_done", "frame": 3, "camera": "wrist", "seconds": 1.2,
"done": 7, "total": 40}`` after each image, and optionally
``{"type": "device", "device": "GPU", "backend": "CUDA", "names": [...]}``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

EventHandler = Callable[[dict], None]


@dataclass
class FrameTask:
    index: int
    layout: Path
    outputs: dict[str, dict[str, Path]]  # camera name -> {"image": path, "raw": path}


@dataclass
class RenderJob:
    assets: dict[str, Path]  # asset name -> canonical .glb
    render: dict  # RenderSpec as a dict (samples, denoise, device, gpu_backend)
    frames: list[FrameTask] = field(default_factory=list)
    workdir: Path = Path(".")


@dataclass
class BackendStatus:
    available: bool
    detail: str


class BackendError(RuntimeError):
    pass


class Backend(ABC):
    name: str = ""
    description: str = ""

    @abstractmethod
    def status(self) -> BackendStatus:
        """Whether this backend can run here, and how (path, version...)."""

    @abstractmethod
    def devices(self) -> dict:
        """Compute devices the backend can use, e.g. {"gpu": [...], "cpu": ...}."""

    @abstractmethod
    def render(self, job: RenderJob, on_event: EventHandler) -> None:
        """Render every frame in ``job``; raise BackendError on failure."""
