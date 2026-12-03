"""Physics stage: let objects fall and settle so piles and contacts look real.

This runs on the host with MuJoCo and only produces poses, so every render
backend gets the same physically settled scene. Each object collides as its
convex hull, which is good enough for resting poses of most parts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import mujoco
except ImportError:  # physics is optional; layout falls back to placement
    mujoco = None

TIMESTEP = 0.001


def available() -> bool:
    return mujoco is not None


@dataclass
class Body:
    hull: np.ndarray  # (N, 3) hull vertices in the body frame, already scaled
    pos: np.ndarray  # (3,) start position
    quat: np.ndarray  # (4,) start orientation (w, x, y, z)


def _fmt(a) -> str:
    return " ".join(f"{v:.6g}" for v in np.ravel(a))


def build_xml(bodies: list[Body], static_boxes: list[tuple[np.ndarray, np.ndarray]]) -> str:
    assets, world = [], ['<geom type="plane" size="5 5 0.1" friction="0.9 0.005 0.0001"/>']
    for centre, extents in static_boxes:
        world.append(f'<geom type="box" pos="{_fmt(centre)}" size="{_fmt(np.asarray(extents) / 2)}"/>')
    for i, b in enumerate(bodies):
        assets.append(f'<mesh name="m{i}" vertex="{_fmt(b.hull)}"/>')
        world.append(
            f'<body name="b{i}" pos="{_fmt(b.pos)}" quat="{_fmt(b.quat)}"><freejoint/>'
            f'<geom type="mesh" mesh="m{i}" density="800" friction="0.9 0.005 0.0001"/></body>'
        )
    return (
        f'<mujoco><option timestep="{TIMESTEP}" integrator="implicitfast"/>'
        '<default><geom solref="0.004 1" solimp="0.95 0.99 0.001"/></default>'
        f'<asset>{"".join(assets)}</asset><worldbody>{"".join(world)}</worldbody></mujoco>'
    )


def settle(
    bodies: list[Body],
    static_boxes: list[tuple[np.ndarray, np.ndarray]],
    settle_time: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Simulate until objects stop moving; return final (position, quaternion)."""
    if not bodies:
        return []
    if mujoco is None:
        raise RuntimeError("MuJoCo is not installed: pip install mujoco")
    model = mujoco.MjModel.from_xml_string(build_xml(bodies, static_boxes))
    data = mujoco.MjData(model)
    steps = int(settle_time / TIMESTEP)
    for step in range(steps):
        mujoco.mj_step(model, data)
        if step % 100 == 99 and data.time > 0.3 and np.abs(data.qvel).max() < 0.01:
            break
    return [(data.xpos[i + 1].copy(), data.xquat[i + 1].copy()) for i in range(len(bodies))]
