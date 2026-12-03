from __future__ import annotations

import numpy as np
import pytest
import trimesh

from synthesizer.assets import prepare_assets, prepare_file, primitive_mesh
from synthesizer.spec import PRIMITIVE_SHAPES


@pytest.mark.parametrize("shape", PRIMITIVE_SHAPES)
def test_primitive_mesh_normalised(shape):
    m = primitive_mesh(shape)
    assert m.extents.max() == pytest.approx(1.0)
    np.testing.assert_allclose(m.bounds.mean(axis=0), 0.0, atol=1e-9)


def test_primitive_mesh_unknown():
    with pytest.raises(ValueError):
        primitive_mesh("teapot")


def _y_up_box():
    # In the file (Y up): 0.2 wide (x), 0.6 tall (y), 0.1 deep (z), off-centre.
    m = trimesh.creation.box(extents=(0.2, 0.6, 0.1))
    m.apply_translation((1.0, 2.0, 3.0))
    return m


@pytest.mark.parametrize("suffix", [".glb", ".obj"])
def test_prepare_file_y_up(tmp_path, suffix):
    src = tmp_path / f"part{suffix}"
    _y_up_box().export(str(src))
    cache = tmp_path / "cache"
    cache.mkdir()
    info = prepare_file("part", src, None, 1.0, cache)
    # Y-up -> Z-up: file y (height) becomes z, file z becomes y.
    np.testing.assert_allclose(info.extents, [0.2, 0.1, 0.6], atol=1e-6)
    assert info.longest == pytest.approx(0.6)
    # Centred on the bounding box.
    np.testing.assert_allclose((info.hull.max(0) + info.hull.min(0)) / 2, 0.0, atol=1e-6)
    np.testing.assert_allclose(info.hull.max(0) - info.hull.min(0), info.extents, atol=1e-6)
    assert info.path.is_file() and info.path.suffix == ".glb"

    # The exported .glb is Y up again: loading it back gives the original extents.
    back = trimesh.load(str(info.path), force="scene")
    np.testing.assert_allclose(back.extents, [0.2, 0.6, 0.1], atol=1e-6)


def test_prepare_file_explicit_z_up_and_unit_scale(tmp_path):
    src = tmp_path / "part_mm.obj"
    trimesh.creation.box(extents=(200, 600, 100)).export(str(src))
    cache = tmp_path / "cache"
    cache.mkdir()
    info = prepare_file("mm", src, "z", 0.001, cache)
    np.testing.assert_allclose(info.extents, [0.2, 0.6, 0.1], atol=1e-6)


def test_prepare_file_cache_hit(tmp_path, monkeypatch):
    src = tmp_path / "part.glb"
    _y_up_box().export(str(src))
    cache = tmp_path / "cache"
    cache.mkdir()
    a = prepare_file("part", src, None, 1.0, cache)

    import synthesizer.assets as assets_mod

    def boom(*a, **k):
        raise AssertionError("cache miss: mesh was reloaded")

    monkeypatch.setattr(assets_mod.trimesh, "load", boom)
    b = prepare_file("part", src, None, 1.0, cache)
    assert b.name == a.name and b.path == a.path
    np.testing.assert_allclose(b.extents, a.extents)
    np.testing.assert_allclose(b.hull, a.hull, atol=1e-6)
    monkeypatch.undo()

    # Different unit scale -> different key -> recomputed.
    c = prepare_file("part", src, None, 2.0, cache)
    np.testing.assert_allclose(c.extents, a.extents * 2, atol=1e-6)


def test_prepare_file_bad_suffix(tmp_path):
    p = tmp_path / "x.fbx"
    p.write_text("x")
    with pytest.raises(ValueError):
        prepare_file("x", p, None, 1.0, tmp_path)


def test_prepare_assets(spec_factory, tmp_path):
    spec = spec_factory(workspace={"type": "bin"})
    a = prepare_assets(spec, tmp_path / "cache")
    assert set(a.targets) == {"cube", "ball"}
    # Distractor primitives whose shape a target primitive already uses are
    # skipped (no unlabelled look-alikes): "box" is the "cube" target's shape.
    assert [d.name for d in a.distractors] == ["__prim_cylinder"]
    assert a.bin is not None
    b = spec.workspace.bin
    np.testing.assert_allclose(
        a.bin.extents,
        [b.inner_size[0] + 2 * b.wall_thickness, b.inner_size[1] + 2 * b.wall_thickness, b.wall_height],
        atol=1e-6,
    )
    for info in a.all():
        assert info.path.is_file()
