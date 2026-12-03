"""Convex decomposition: concave parts collide as several convex pieces."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from synthesizer import physics
from synthesizer.assets import coacd_available, collision_parts, decompose, is_concave, prepare_mesh

pytestmark = [
    pytest.mark.skipif(not coacd_available(), reason="CoACD not installed"),
    pytest.mark.skipif(not physics.available(), reason="MuJoCo not installed"),
]


def ring() -> trimesh.Trimesh:
    m = trimesh.creation.annulus(r_min=0.03, r_max=0.06, height=0.01, sections=48)
    m.apply_translation(-m.bounds.mean(axis=0))
    return m


def test_concavity_check():
    assert is_concave(ring())
    assert not is_concave(trimesh.creation.box(extents=(0.1, 0.05, 0.02)))


def test_ring_decomposes_and_keeps_hole():
    parts = decompose(ring(), max_parts=16)
    assert len(parts) >= 3
    centre = np.zeros((1, 3))
    for p in parts:  # the hole stays empty
        assert not trimesh.convex.convex_hull(p).contains(centre)[0]


def test_collision_parts_cached_and_modes(tmp_path):
    info = prepare_mesh("ring", ring(), tmp_path, ("ring",))
    assert collision_parts(info, "hull", 16, tmp_path) is None
    parts = collision_parts(info, "auto", 16, tmp_path)
    assert parts and len(parts) >= 3
    assert (tmp_path / "ring.parts.json").is_file()
    again = collision_parts(info, "auto", 16, tmp_path)
    assert all(np.allclose(a, b) for a, b in zip(parts, again))
    box = prepare_mesh("box", trimesh.creation.box(extents=(0.1, 0.05, 0.02)), tmp_path, ("box",))
    assert collision_parts(box, "auto", 16, tmp_path) is None  # convex: hull is enough


def _drop_ball_on_ring(parts):
    r = ring()
    hull = trimesh.convex.convex_hull(r.vertices).vertices
    ball = trimesh.creation.icosphere(subdivisions=2, radius=0.012).vertices
    bodies = [
        physics.Body(hull, np.array([0, 0, 0.005]), np.array([1.0, 0, 0, 0]), parts),
        physics.Body(ball, np.array([0, 0, 0.05]), np.array([1.0, 0, 0, 0])),
    ]
    (_, _), (ball_pos, _) = physics.settle(bodies, [], 1.5)
    return ball_pos[2]


def test_ball_falls_through_decomposed_ring():
    on_hull = _drop_ball_on_ring(None)
    through = _drop_ball_on_ring(decompose(ring(), 16))
    assert on_hull > 0.015  # rests on the hull's flat top
    assert through < 0.014  # sits on the floor inside the hole (radius 0.012)
