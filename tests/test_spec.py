from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from synthesizer.spec import DatasetSpec, FileSource, check_files, load_spec


def _base(tmp_path, **kw):
    d = {
        "name": "t",
        "num_frames": 1,
        "output_dir": str(tmp_path),
        "objects": [{"name": "a", "category": "x", "source": {"primitive": "box"}}],
    }
    d.update(kw)
    return d


def test_scalar_coerced_to_range(tmp_path):
    d = _base(tmp_path)
    d["objects"][0]["count"] = 4
    d["objects"][0]["size"] = 0.2
    d["lighting"] = {"irradiance": 2}
    s = DatasetSpec.model_validate(d)
    assert s.objects[0].count == (4, 4)
    assert s.objects[0].size == (0.2, 0.2)
    assert s.lighting.irradiance == (2.0, 2.0)


def test_pair_kept(tmp_path):
    d = _base(tmp_path)
    d["objects"][0]["count"] = [1, 5]
    assert DatasetSpec.model_validate(d).objects[0].count == (1, 5)


@pytest.mark.parametrize("field,value", [("count", [5, 1]), ("size", [0.3, 0.1])])
def test_min_greater_than_max_rejected(tmp_path, field, value):
    d = _base(tmp_path)
    d["objects"][0][field] = value
    with pytest.raises(ValidationError, match="greater than max"):
        DatasetSpec.model_validate(d)


def test_unknown_keys_rejected(tmp_path):
    with pytest.raises(ValidationError):
        DatasetSpec.model_validate(_base(tmp_path, bogus=1))
    d = _base(tmp_path)
    d["objects"][0]["colour"] = "red"
    with pytest.raises(ValidationError):
        DatasetSpec.model_validate(d)
    with pytest.raises(ValidationError):
        DatasetSpec.model_validate(_base(tmp_path, render={"sample": 3}))


def test_unique_object_names(tmp_path):
    d = _base(tmp_path)
    d["objects"].append({"name": "a", "category": "y", "source": {"primitive": "sphere"}})
    with pytest.raises(ValidationError, match="unique"):
        DatasetSpec.model_validate(d)


def test_unique_camera_names(tmp_path):
    d = _base(tmp_path, cameras=[{"type": "fixed", "name": "c"}, {"type": "wrist", "name": "c"}])
    with pytest.raises(ValidationError, match="unique"):
        DatasetSpec.model_validate(d)


def test_primitive_default_size(tmp_path):
    s = DatasetSpec.model_validate(_base(tmp_path))
    assert s.objects[0].size == (0.05, 0.1)


def test_file_source_keeps_size_none(tmp_path):
    d = _base(tmp_path)
    d["objects"][0]["source"] = {"file": "m.obj"}
    s = DatasetSpec.model_validate(d)
    assert isinstance(s.objects[0].source, FileSource)
    assert s.objects[0].size is None


def test_load_spec_resolves_relative_paths(tmp_path):
    sub = tmp_path / "specs"
    sub.mkdir()
    d = _base(tmp_path, output_dir="out/ds")
    d["objects"][0]["source"] = {"file": "meshes/part.obj"}
    d["environment"] = {"hdri_dir": "hdris"}
    d["distractors"] = {"asset_dir": "/abs/clutter"}
    p = sub / "spec.yaml"
    p.write_text(yaml.safe_dump(d))
    s = load_spec(p)
    base = sub.resolve()
    assert s.output_dir == base / "out/ds"
    assert s.objects[0].source.file == base / "meshes/part.obj"
    assert s.environment.hdri_dir == base / "hdris"
    assert s.distractors.asset_dir == Path("/abs/clutter")
    assert s.workspace.surface.texture_dir is None


def test_check_files_reports_missing(tmp_path):
    (tmp_path / "empty_hdri").mkdir()
    good = tmp_path / "good.obj"
    good.write_text("v 0 0 0\n")
    bad_fmt = tmp_path / "thing.fbx"
    bad_fmt.write_text("x")
    d = _base(tmp_path)
    d["objects"] = [
        {"name": "missing", "category": "x", "source": {"file": str(tmp_path / "nope.glb")}},
        {"name": "good", "category": "x", "source": {"file": str(good)}},
        {"name": "fmt", "category": "x", "source": {"file": str(bad_fmt)}},
    ]
    d["environment"] = {"hdri_dir": str(tmp_path / "empty_hdri")}
    problems = check_files(DatasetSpec.model_validate(d))
    text = "\n".join(problems)
    assert len(problems) == 3, problems
    assert "'missing'" in text and "not found" in text
    assert "'fmt'" in text and "unsupported" in text
    assert "environment.hdri_dir" in text
    assert "'good'" not in text


def test_check_files_ok(tmp_path):
    assert check_files(DatasetSpec.model_validate(_base(tmp_path))) == []


def test_categories_first_seen_order(tmp_path):
    d = _base(tmp_path)
    d["objects"] = [
        {"name": n, "category": c, "source": {"primitive": "box"}}
        for n, c in [("a", "zeta"), ("b", "alpha"), ("c", "zeta"), ("d", "mid"), ("e", "alpha")]
    ]
    assert DatasetSpec.model_validate(d).categories() == ["zeta", "alpha", "mid"]


def test_camera_resolution_default_and_override(tmp_path):
    d = _base(tmp_path, render={"resolution": [320, 240]},
              cameras=[{"type": "fixed", "name": "a"}, {"type": "wrist", "name": "b", "resolution": [64, 48]}])
    s = DatasetSpec.model_validate(d)
    assert s.camera_resolution(s.cameras[0]) == (320, 240)
    assert s.camera_resolution(s.cameras[1]) == (64, 48)


def test_intrinsics_need_resolution(tmp_path):
    k = {"fx": 500, "fy": 500, "cx": 320, "cy": 240}
    with pytest.raises(ValidationError, match="resolution"):
        DatasetSpec.model_validate(_base(tmp_path, cameras=[{"type": "fixed", "name": "c", "intrinsics": k}]))
    s = DatasetSpec.model_validate(
        _base(tmp_path, cameras=[{"type": "fixed", "name": "c", "intrinsics": k, "resolution": [640, 480]}]))
    assert s.cameras[0].intrinsics.fx == 500
