from __future__ import annotations

import json

import numpy as np
import pytest

from synthesizer import physics
from synthesizer.assets import prepare_assets
from synthesizer.geometry import project
from synthesizer.layout import LayoutSampler

needs_mujoco = pytest.mark.skipif(not physics.available(), reason="MuJoCo not installed")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("asset_cache")


def _sampler(spec, cache):
    return LayoutSampler(spec, prepare_assets(spec, cache))


@pytest.fixture(scope="module")
def table(tmp_path_factory, cache):
    from conftest import make_spec

    spec = make_spec(tmp_path_factory.mktemp("table"))
    return spec, _sampler(spec, cache)


def test_determinism(table):
    _, s = table
    a, b = s.sample_frame(0), s.sample_frame(0)
    assert json.dumps(a) == json.dumps(b)
    c = s.sample_frame(1)
    assert json.dumps(a) != json.dumps(c)
    assert c["index"] == 1


def test_json_serialisable(table):
    _, s = table
    f = s.sample_frame(0)
    back = json.loads(json.dumps(f))
    assert back == f
    assert set(f) >= {"index", "objects", "cameras", "lights", "environment", "surface"}
    for o in f["objects"]:
        assert "_info" not in o
        assert np.array(o["pose"]).shape == (4, 4)


def test_instance_ids(table):
    spec, s = table
    for i in range(3):
        f = s.sample_frame(i)
        targets = [o for o in f["objects"] if o["category"] is not None]
        ids = [o["instance_id"] for o in targets]
        assert all(i > 0 for i in ids)
        assert len(set(ids)) == len(ids)
        assert all(o["instance_id"] == 0 for o in f["objects"] if o["category"] is None)
        n_min = sum(o.count[0] for o in spec.objects)
        n_max = sum(o.count[1] for o in spec.objects)
        assert n_min <= len(targets) <= n_max


def _lowest_points(spec, sampler, frame):
    infos = {a.name: a for a in sampler.assets.all()}
    out = []
    for o in frame["objects"]:
        if o["asset"] == "__bin":
            continue
        P = np.array(o["pose"])
        hull = infos[o["asset"]].hull * np.array(o["scale"])
        world = hull @ P[:3, :3].T + P[:3, 3]
        out.append(world[:, 2].min())
    return np.array(out)


@needs_mujoco
def test_physics_table_not_below_surface(table):
    spec, s = table
    assert s.use_physics
    for i in range(2):
        low = _lowest_points(spec, s, s.sample_frame(i))
        assert (low >= s.surface_z - 1e-3).all(), low


def _bin_frame(tmp_path, cache, seed):
    from conftest import make_spec

    spec = make_spec(tmp_path, workspace={"type": "bin"}, seed=seed)
    s = _sampler(spec, cache)
    assert s.surface_z == spec.workspace.bin.wall_thickness
    f = s.sample_frame(0)
    assert sum(o["asset"] == "__bin" for o in f["objects"]) == 1
    return spec, s, f


def _in_bin(spec, f):
    ix, iy = spec.workspace.bin.inner_size
    xy = np.array([np.array(o["pose"])[:2, 3] for o in f["objects"] if o["asset"] != "__bin"])
    return (np.abs(xy[:, 0]) <= ix / 2 + 0.01) & (np.abs(xy[:, 1]) <= iy / 2 + 0.01)


@needs_mujoco
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_physics_bin_not_below_floor(tmp_path, cache, seed):
    """Objects that settle inside the bin rest on (not in) its floor."""
    spec, s, f = _bin_frame(tmp_path, cache, seed)
    low = _lowest_points(spec, s, f)
    inside = _in_bin(spec, f)
    assert inside.any()
    assert (low[inside] >= s.surface_z - 1e-3).all(), low


@needs_mujoco
def test_physics_bin_objects_stay_in_bin(tmp_path, cache):
    bad = []
    for seed in range(20):
        spec, s, f = _bin_frame(tmp_path, cache, seed)
        low = _lowest_points(spec, s, f)
        if not _in_bin(spec, f).all() or (low < s.surface_z - 1e-3).any():
            bad.append(seed)
    assert not bad, f"objects escaped the bin for seeds {bad}"


def test_place_mode_on_surface(tmp_path, cache):
    from conftest import make_spec

    spec = make_spec(tmp_path, physics={"mode": "place"})
    s = _sampler(spec, cache)
    assert not s.use_physics
    low = _lowest_points(spec, s, s.sample_frame(0))
    np.testing.assert_allclose(low, 0.0, atol=1e-6)


@pytest.mark.parametrize("need", [1, 3])
def test_fixed_camera_sees_targets(tmp_path, cache, need):
    from conftest import make_spec

    spec = make_spec(tmp_path, output={"min_visible_objects": need},
                     cameras=[{"type": "fixed", "name": "top"}], render={"resolution": [160, 120]})
    s = _sampler(spec, cache)
    for i in range(3):
        f = s.sample_frame(i)
        (cam,) = f["cameras"]
        assert cam["name"] == "top" and cam["resolution"] == [160, 120]
        pts = np.array([o["pose"] for o in f["objects"] if o["instance_id"]])[:, :3, 3]
        uv, z = project(np.array(cam["K"]), np.array(cam["cam2world"]), pts)
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 160) & (uv[:, 1] >= 0) & (uv[:, 1] < 120)
        assert inside.sum() >= need


def test_wrist_camera_aims_at_object(tmp_path, cache):
    from conftest import make_spec

    spec = make_spec(tmp_path, physics={"mode": "place"},
                     cameras=[{"type": "wrist", "name": "hand", "target_jitter": 0.0}])
    s = _sampler(spec, cache)
    f = s.sample_frame(0)
    (cam,) = f["cameras"]
    c2w = np.array(cam["cam2world"])
    assert c2w[2, 3] > 0  # above the table
    assert c2w[2, 2] < 0  # looking downwards


# ------------------------------------------------------- randomization levels
def _views_sampler(tmp_path, cache, per_view):
    from conftest import make_spec

    spec = make_spec(tmp_path)
    spec.randomization.views_per_scene = 3
    spec.randomization.per_view = per_view
    return spec, _sampler(spec, cache)


def _poses(frame):
    return [(o["asset"], o["pose"]) for o in frame["objects"]]


def test_views_share_physics(tmp_path, cache):
    spec, s = _views_sampler(tmp_path, cache, ["lighting"])
    f0, f1, f2, f3 = (s.sample_frame(i) for i in range(4))
    assert (f0["scene"], f0["view"]) == (0, 0) and (f2["scene"], f2["view"]) == (0, 2)
    assert (f3["scene"], f3["view"]) == (1, 0)
    assert _poses(f0) == _poses(f1) == _poses(f2)  # one physics run per scene
    assert _poses(f3) != _poses(f0)
    assert f0["cameras"] != f1["cameras"]  # cameras always change per view
    assert f0["lights"] != f1["lights"]  # per_view item
    assert f0["environment"] == f1["environment"] == f2["environment"]  # per-scene items
    assert f0["surface"] == f1["surface"]
    assert [o["material"] for o in f0["objects"]] == [o["material"] for o in f1["objects"]]


def test_per_view_materials(tmp_path, cache):
    _, s = _views_sampler(tmp_path, cache, ["materials"])
    f0, f1 = s.sample_frame(0), s.sample_frame(1)
    assert _poses(f0) == _poses(f1)
    assert f0["lights"] == f1["lights"]
    rand0 = [o["material"] for o in f0["objects"] if o["material"]["mode"] == "random"]
    rand1 = [o["material"] for o in f1["objects"] if o["material"]["mode"] == "random"]
    assert rand0 and rand0 != rand1


def test_view_is_reproducible_alone(tmp_path, cache):
    """A frame rendered on its own (other machine, resume) matches the sequential run."""
    spec, s = _views_sampler(tmp_path, cache, ["lighting", "surface"])
    seq = [s.sample_frame(i) for i in range(5)]
    fresh = _sampler(spec, cache)
    assert json.dumps(fresh.sample_frame(4)) == json.dumps(seq[4])
    assert json.dumps(fresh.sample_frame(1)) == json.dumps(seq[1])
