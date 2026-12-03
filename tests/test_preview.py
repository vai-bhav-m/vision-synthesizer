"""Preview spec scaling and mesh inspection (no rendering)."""

from __future__ import annotations

import pytest
import trimesh

from synthesizer.preview import PREVIEW_MAX_WIDTH, PREVIEW_SAMPLES, mesh_report, preview_spec


def test_preview_spec_scales_resolution_and_intrinsics(spec_factory, tmp_path):
    spec = spec_factory(
        num_frames=200,
        render={"resolution": [640, 480], "samples": 128},
        cameras=[
            {"name": "cal", "type": "fixed", "resolution": [1280, 720],
             "intrinsics": {"fx": 910.0, "fy": 905.0, "cx": 640.0, "cy": 360.0}},
            {"name": "default_res", "type": "fixed"},
            {"name": "small", "type": "wrist", "resolution": [320, 240]},
        ],
    )
    before = spec.model_dump()
    p = preview_spec(spec, tmp_path / "pv", 2)

    assert spec.model_dump() == before, "preview_spec mutated the original spec"
    assert p.num_frames == 2 and p.output_dir == tmp_path / "pv"
    assert p.render.samples == PREVIEW_SAMPLES

    cal, default_res, small = p.cameras
    assert cal.resolution == (480, 270)
    f = 480 / 1280
    k = cal.intrinsics
    assert (k.fx, k.fy, k.cx, k.cy) == pytest.approx((910 * f, 905 * f, 640 * f, 360 * f))
    # principal point stays at the image centre after scaling
    assert (k.cx, k.cy) == pytest.approx((cal.resolution[0] / 2, cal.resolution[1] / 2))
    assert default_res.resolution == (480, 360)
    assert small.resolution == (320, 240)  # already small: not upscaled
    for cam in p.cameras:
        assert p.camera_resolution(cam)[0] <= PREVIEW_MAX_WIDTH


def test_preview_spec_keeps_low_samples(spec_factory, tmp_path):
    spec = spec_factory(render={"samples": 4})
    assert preview_spec(spec, tmp_path, 1).render.samples == 4


@pytest.mark.parametrize(
    "extents, suffix, units, scale, up",
    [
        ((120.0, 40.0, 25.0), ".stl", "mm", 0.001, "z"),
        ((8.0, 4.0, 2.0), ".ply", "cm", 0.01, "z"),
        ((0.12, 0.04, 0.025), ".obj", "m", 1.0, "y"),
        ((0.3, 0.2, 0.1), ".glb", "m", 1.0, "y"),
    ],
)
def test_mesh_report_unit_guess(tmp_path, extents, suffix, units, scale, up):
    path = tmp_path / f"part{suffix}"
    trimesh.creation.box(extents=extents).export(path)
    r = mesh_report(path)
    assert r["guessed_units"] == units
    assert r["guessed_unit_scale"] == scale
    assert r["default_up_axis"] == up
    assert r["format"] == suffix
    assert sorted(r["extents_in_file_units"]) == pytest.approx(sorted(extents), rel=1e-4)
    assert r["longest_side_if_units_are"]["mm"] == pytest.approx(max(extents) * 0.001, rel=1e-4)
    assert r["vertices"] >= 8 and r["faces"] >= 12
    assert r["watertight"] is True


def test_mesh_report_no_geometry(tmp_path):
    path = tmp_path / "empty.obj"
    path.write_text("# nothing here\n")
    with pytest.raises(ValueError):
        mesh_report(path)
