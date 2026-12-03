from __future__ import annotations

import numpy as np
import pytest

from synthesizer.geometry import (
    intrinsics_from_fov,
    kelvin_to_rgb,
    look_at,
    project,
    quat_to_mat,
    random_quat,
)


def test_random_quat_unit():
    rng = np.random.default_rng(0)
    for _ in range(200):
        assert np.linalg.norm(random_quat(rng)) == pytest.approx(1.0, abs=1e-12)


def test_quat_to_mat_orthonormal():
    rng = np.random.default_rng(1)
    for _ in range(200):
        R = quat_to_mat(random_quat(rng))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


def test_quat_to_mat_identity_and_known():
    np.testing.assert_allclose(quat_to_mat([1, 0, 0, 0]), np.eye(3), atol=1e-12)
    # 90 deg about z: x -> y
    s = np.sqrt(0.5)
    np.testing.assert_allclose(quat_to_mat([s, 0, 0, s]) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


@pytest.mark.parametrize(
    "eye,target,roll",
    [
        ((0.0, -0.45, 0.75), (0.0, 0.0, 0.0), 0.0),
        ((0.3, 0.2, 0.5), (0.05, -0.02, 0.01), 0.4),
        ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 0.0),  # straight down
        ((0.1, 0.1, 0.8), (0.1, 0.1, 0.0), 1.2),  # straight down, rolled
    ],
)
def test_look_at_target_on_optical_axis(eye, target, roll):
    c2w = look_at(np.array(eye), np.array(target), roll)
    R = c2w[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(c2w[:3, 3], eye)
    K = intrinsics_from_fov(60, 640, 480)
    uv, z = project(K, c2w, np.array([target]))
    np.testing.assert_allclose(uv[0], [320, 240], atol=1e-6)
    assert z[0] == pytest.approx(np.linalg.norm(np.subtract(target, eye)))


def test_look_at_image_up_is_world_up():
    """With no roll, a point above the target projects above the centre (smaller v)."""
    c2w = look_at(np.array([0.0, -0.5, 0.5]), np.zeros(3))
    K = intrinsics_from_fov(60, 640, 480)
    uv, _ = project(K, c2w, np.array([[0, 0, 0.05], [0.05, 0, 0]]))
    assert uv[0, 1] < 240
    assert uv[1, 0] > 320  # +x world is to the right when looking along +y


def test_intrinsics_from_fov():
    K = intrinsics_from_fov(90, 640, 480)
    np.testing.assert_allclose(K, [[320, 0, 320], [0, 320, 240], [0, 0, 1]], atol=1e-9)
    K = intrinsics_from_fov(60, 100, 50)
    assert K[0, 0] == pytest.approx(50 / np.tan(np.radians(30)))
    assert K[0, 0] == K[1, 1]


@pytest.mark.parametrize("k", [1000, 1900, 2000, 3000, 5000, 6500, 6600, 6700, 10000, 40000])
def test_kelvin_to_rgb_bounds(k):
    rgb = kelvin_to_rgb(k)
    assert len(rgb) == 3
    assert all(0.0 <= c <= 1.0 for c in rgb)
    assert max(rgb) == pytest.approx(1.0)


def test_kelvin_warm_vs_cool():
    warm, cool = kelvin_to_rgb(3000), kelvin_to_rgb(9000)
    assert warm[0] >= warm[2]
    assert cool[2] >= cool[0]
