"""Render backends. Blender is the default; others plug in by name."""

from __future__ import annotations

from .base import Backend, BackendError, BackendStatus, FrameTask, RenderJob
from .blender import BlenderBackend

BACKENDS: dict[str, type[Backend]] = {
    BlenderBackend.name: BlenderBackend,
}


def get_backend(name: str, **options) -> Backend:
    try:
        cls = BACKENDS[name]
    except KeyError:
        raise BackendError(f"unknown backend {name!r}; available: {', '.join(BACKENDS)}") from None
    return cls(**options)


__all__ = [
    "BACKENDS", "Backend", "BackendError", "BackendStatus", "FrameTask", "RenderJob", "get_backend",
]
