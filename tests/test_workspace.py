"""Workspace sandboxing and spec handling for the MCP layer."""

from __future__ import annotations

import os

import pytest
import trimesh
import yaml

from synthesizer.workspace import Workspace, WorkspaceError, content_hash

SPEC = {
    "name": "demo",
    "num_frames": 3,
    "objects": [{"name": "cube", "category": "box", "source": {"primitive": "box"}, "count": 1}],
    "cameras": [{"name": "top", "type": "fixed", "position": [0, -0.4, 0.7]}],
}


def dump(**overrides) -> str:
    return yaml.safe_dump({**SPEC, **overrides})


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "ws")


@pytest.fixture
def outside(tmp_path):
    d = tmp_path / "outside"
    d.mkdir()
    return d


def write_box(path, extents=(0.1, 0.05, 0.02)):
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=extents).export(path)
    return path


# ------------------------------------------------------------------ paths
def test_layout_created(ws):
    for sub in ("assets", "datasets", "previews", "jobs"):
        assert (ws.root / sub).is_dir()


def test_relative_paths_resolve_to_root(ws):
    assert ws.readable("assets/a.stl") == ws.root / "assets" / "a.stl"
    assert ws.writable("datasets/x") == ws.root / "datasets" / "x"
    assert ws.writable(ws.root) == ws.root


@pytest.mark.parametrize("path", ["../escape.txt", "datasets/../../escape", "/etc/passwd", "/tmp"])
def test_writable_refuses_outside(ws, path):
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        ws.writable(path)
    with pytest.raises(WorkspaceError):
        ws.readable(path)


def test_sibling_with_common_prefix_is_outside(ws, tmp_path):
    sibling = tmp_path / (ws.root.name + "_evil")
    sibling.mkdir()
    with pytest.raises(WorkspaceError):
        ws.writable(sibling / "f")


def test_symlink_pointing_outside_refused(ws, outside):
    os.symlink(outside, ws.root / "link")
    with pytest.raises(WorkspaceError):
        ws.writable("link/file.txt")
    with pytest.raises(WorkspaceError):
        ws.readable("link/file.txt")


def test_read_dirs_are_read_only(tmp_path, outside):
    ws = Workspace(tmp_path / "ws", read_dirs=[outside])
    assert ws.readable(outside / "part.stl") == outside / "part.stl"
    with pytest.raises(WorkspaceError, match="writes are only allowed"):
        ws.writable(outside / "part.stl")


# ------------------------------------------------------------------ names
@pytest.mark.parametrize("name", ["ok", "My_spec-2", "a" * 64])
def test_valid_spec_names(ws, name):
    assert ws.spec_path(name) == ws.root / f"{name}.yaml"


@pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "-x", "a b", "x.yaml", "a" * 65, "..", "a\\b"])
def test_invalid_spec_names(ws, name):
    with pytest.raises(WorkspaceError, match="invalid spec name"):
        ws.spec_path(name)
    with pytest.raises(WorkspaceError):
        ws.dataset_dir(name)


# ------------------------------------------------------------------ parsing
def test_parse_spec_bad_yaml(ws):
    with pytest.raises(WorkspaceError, match="not valid YAML"):
        ws.parse_spec("name: [unclosed\n  - x: :")


def test_parse_spec_not_mapping(ws):
    with pytest.raises(WorkspaceError, match="mapping"):
        ws.parse_spec("- a\n- b\n")


def test_parse_spec_schema_error_is_readable(ws):
    with pytest.raises(WorkspaceError) as e:
        ws.parse_spec(dump(num_frames=0, bogus_key=1))
    msg = str(e.value)
    assert msg.startswith("spec is invalid:")
    assert "- num_frames:" in msg
    assert "bogus_key" in msg
    assert "pydantic" not in msg.lower()  # no raw pydantic dump / URLs


def test_default_output_dir(ws):
    spec = ws.parse_spec(dump())
    assert spec.output_dir == ws.root / "datasets" / "demo"


def test_relative_output_dir_resolves_to_root(ws):
    spec = ws.parse_spec(dump(output_dir="datasets/other"))
    assert spec.output_dir == ws.root / "datasets" / "other"


def test_output_dir_outside_refused(ws, outside):
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        ws.parse_spec(dump(output_dir=str(outside / "ds")))
    with pytest.raises(WorkspaceError):
        ws.parse_spec(dump(output_dir="../escape"))


def _file_obj(path):
    return [{"name": "part", "category": "part", "source": {"file": str(path)}, "count": 1}]


def test_mesh_inside_workspace_ok(ws):
    write_box(ws.root / "assets" / "part.stl")
    spec = ws.parse_spec(dump(objects=_file_obj("assets/part.stl")))
    assert spec.objects[0].source.file == ws.root / "assets" / "part.stl"


def test_mesh_outside_allowed_folders_refused(ws, outside):
    mesh = write_box(outside / "part.stl")
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        ws.parse_spec(dump(objects=_file_obj(mesh)))
    with pytest.raises(WorkspaceError, match="outside"):
        ws.parse_spec(dump(objects=_file_obj("../outside/part.stl")))


def test_mesh_in_read_dir_ok(tmp_path, outside):
    mesh = write_box(outside / "part.stl")
    ws = Workspace(tmp_path / "ws", read_dirs=[outside])
    assert ws.parse_spec(dump(objects=_file_obj(mesh))).objects[0].source.file == mesh


def test_dirs_outside_refused(ws, outside):
    (outside / "t.png").write_bytes(b"x")
    with pytest.raises(WorkspaceError, match="outside"):
        ws.parse_spec(dump(workspace={"surface": {"texture_dir": str(outside)}}))


def test_missing_mesh_reported(ws):
    with pytest.raises(WorkspaceError, match="missing files"):
        ws.parse_spec(dump(objects=_file_obj("assets/nope.stl")))


def test_load_spec_and_names(ws):
    with pytest.raises(WorkspaceError, match="no spec named"):
        ws.load_spec("demo")
    ws.spec_path("demo").write_text(dump())
    ws.spec_path("b").write_text(dump(name="b"))
    assert ws.spec_names() == ["b", "demo"]
    assert ws.load_spec("demo").name == "demo"


# ------------------------------------------------------------------ hashing
def test_content_hash_ignores_size_and_quality(ws):
    base = content_hash(ws.parse_spec(dump()))
    assert content_hash(ws.parse_spec(dump(num_frames=500))) == base
    assert content_hash(ws.parse_spec(dump(output_dir="datasets/elsewhere"))) == base
    assert content_hash(ws.parse_spec(dump(render={"samples": 512, "resolution": [1920, 1080]}))) == base


def test_content_hash_changes_with_scene(ws):
    base = content_hash(ws.parse_spec(dump()))
    objs = [{"name": "cube", "category": "box", "source": {"primitive": "box"}, "count": 3}]
    assert content_hash(ws.parse_spec(dump(objects=objs))) != base
    cams = [{"name": "top", "type": "fixed", "position": [0, -0.5, 0.9]}]
    assert content_hash(ws.parse_spec(dump(cameras=cams))) != base
    assert content_hash(ws.parse_spec(dump(seed=5))) != base
