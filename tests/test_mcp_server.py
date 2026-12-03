"""MCP server tools through the in-process client (no Blender needed except where marked)."""

from __future__ import annotations

import asyncio
import json
import time

import numpy as np
import pytest
import trimesh
import yaml
from mcp.client import Client
from mcp.types import ImageContent, TextContent
from PIL import Image

from synthesizer.mcp_server import build_server
from synthesizer.spec import DatasetSpec
from synthesizer.workspace import Workspace, content_hash
from synthesizer.writers.coco import rle_encode

TINY = {
    "name": "tiny",
    "seed": 3,
    "num_frames": 1,
    "objects": [
        {"name": "cube", "category": "box", "source": {"primitive": "box"}, "count": 1, "size": 0.1},
        {"name": "ball", "category": "sphere", "source": {"primitive": "sphere"}, "count": 1, "size": 0.1},
    ],
    "cameras": [{"type": "fixed", "name": "top", "position": [0, -0.3, 0.6],
                 "position_jitter": 0, "look_at_jitter": 0, "roll_jitter_deg": 0}],
    "physics": {"mode": "place"},
    "render": {"resolution": [96, 72], "samples": 4, "denoise": False, "device": "cpu"},
    "output": {"min_visible_objects": 1, "min_visible_pixels": 10},
}
TINY_YAML = yaml.safe_dump(TINY)


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "ws")


def run(ws, fn):
    """Run ``await fn(client)`` against an in-process server for ``ws``."""

    async def main():
        async with Client(build_server(ws)) as c:
            return await fn(c)

    return asyncio.run(main())


def call(ws, tool, args=None):
    return run(ws, lambda c: c.call_tool(tool, args or {}))


def text(result) -> str:
    return "\n".join(c.text for c in result.content if isinstance(c, TextContent))


def data(result):
    assert not result.is_error, text(result)
    return json.loads(result.content[0].text)


def mark_previewed(ws, spec_name):
    spec = ws.load_spec(spec_name)
    d = ws.root / "previews" / content_hash(spec)
    d.mkdir(parents=True)
    (d / "_preview_ok.json").write_text(json.dumps({"spec": spec_name}))


# --------------------------------------------------------------- discovery
EXPECTED_TOOLS = {
    "workspace_info", "get_spec_guide", "list_templates", "inspect_asset", "validate_spec",
    "save_spec", "read_spec", "render_preview", "start_generation", "job_status", "cancel_job",
    "dataset_summary", "list_devices", "estimate_time", "create_asset_from_image",
}


def test_tool_list_has_no_ctx_parameter(ws):
    tools = run(ws, lambda c: c.list_tools()).tools
    assert {t.name for t in tools} == EXPECTED_TOOLS
    for t in tools:
        assert t.description, t.name
        props = t.input_schema.get("properties", {})
        assert "ctx" not in props and "context" not in props, t.name
        assert "ctx" not in t.input_schema.get("required", []), t.name
    by_name = {t.name: t for t in tools}
    assert set(by_name["start_generation"].input_schema["required"]) == {"spec_name", "user_approved"}
    assert by_name["inspect_asset"].input_schema["required"] == ["path"]


def test_workspace_info(tmp_path):
    ro = tmp_path / "cad"
    ro.mkdir()
    trimesh.creation.box(extents=(1, 1, 1)).export(ro / "a.stl")
    ws = Workspace(tmp_path / "ws", read_dirs=[ro])
    trimesh.creation.box(extents=(1, 1, 1)).export(ws.root / "assets" / "b.obj")
    ws.spec_path("tiny").write_text(TINY_YAML)
    ws.spec_path("broken").write_text("name: [")
    (ws.root / "datasets" / "old" / "annotations").mkdir(parents=True)
    (ws.root / "datasets" / "old" / "annotations" / "stats.json").write_text('{"images": 4}')

    info = data(call(ws, "workspace_info"))
    assert info["workspace"] == str(ws.root)
    assert info["read_only_folders"] == [str(ro)]
    assert set(info["mesh_files"]) == {str(ws.root / "assets" / "b.obj"), str(ro / "a.stl")}
    specs = {s["name"]: s for s in info["specs"]}
    assert specs["tiny"] == {"name": "tiny", "num_frames": 1, "cameras": ["top"], "previewed": False}
    assert "YAML" in specs["broken"]["error"]
    assert info["datasets"] == [{"name": "old", "images": 4}]
    assert info["jobs"] == []


def test_list_templates_parse(ws):
    templates = data(call(ws, "list_templates"))
    assert {"bin_picking", "custom_mesh"} <= set(templates)
    for name, text_ in templates.items():
        DatasetSpec.model_validate(yaml.safe_load(text_))


def test_get_spec_guide(ws):
    with_schema = text(call(ws, "get_spec_guide"))
    without = text(call(ws, "get_spec_guide", {"include_schema": False}))
    assert "metres" in without and "JSON schema" not in without
    assert with_schema.startswith(without)
    schema = json.loads(with_schema.split("JSON schema:\n", 1)[1])
    assert "objects" in schema["properties"]


# --------------------------------------------------------------- specs
def test_validate_spec(ws):
    ok = data(call(ws, "validate_spec", {"spec_yaml": TINY_YAML}))
    assert ok == {"valid": True, "name": "tiny", "images": 1, "categories": ["box", "sphere"],
                  "output_dir": str(ws.root / "datasets" / "tiny")}
    bad = data(call(ws, "validate_spec", {"spec_yaml": yaml.safe_dump({**TINY, "num_frames": 0})}))
    assert bad["valid"] is False and "num_frames" in bad["problems"]
    bad = data(call(ws, "validate_spec", {"spec_yaml": yaml.safe_dump({**TINY, "output_dir": "/etc/x"})}))
    assert bad["valid"] is False and "outside the workspace" in bad["problems"]
    assert data(call(ws, "validate_spec", {"spec_yaml": "a: [b"}))["valid"] is False


def test_save_then_read_spec(ws):
    saved = data(call(ws, "save_spec", {"name": "tiny", "spec_yaml": TINY_YAML}))
    assert saved["saved"] == str(ws.root / "tiny.yaml")
    assert saved["images"] == 1 and saved["previewed"] is False
    r = call(ws, "read_spec", {"name": "tiny"})
    assert not r.is_error and text(r) == TINY_YAML


def test_save_spec_refuses_invalid(ws):
    r = call(ws, "save_spec", {"name": "tiny", "spec_yaml": "num_frames: -1"})
    assert r.is_error and "invalid" in text(r)
    assert not (ws.root / "tiny.yaml").exists()


@pytest.mark.parametrize("name", ["../evil", "sub/evil", "..", "/tmp/evil", "evil.yaml"])
def test_save_spec_refuses_traversal(ws, name):
    r = call(ws, "save_spec", {"name": name, "spec_yaml": TINY_YAML})
    assert r.is_error and "invalid spec name" in text(r)
    assert not (ws.root.parent / "evil.yaml").exists()
    assert list(ws.root.glob("*.yaml")) == []


def test_read_spec_errors(ws):
    assert call(ws, "read_spec", {"name": "missing"}).is_error
    r = call(ws, "read_spec", {"name": "../../etc/passwd"})
    assert r.is_error and "invalid spec name" in text(r)


# ---------------------------------------------------------- generation
def test_start_generation_requires_preview_and_approval(ws, fake_job):
    ws.spec_path("tiny").write_text(TINY_YAML)
    r = call(ws, "start_generation", {"spec_name": "tiny", "user_approved": True})
    assert r.is_error and "no preview" in text(r)

    mark_previewed(ws, "tiny")
    r = call(ws, "start_generation", {"spec_name": "tiny", "user_approved": False})
    assert r.is_error and "not approved" in text(r)
    assert fake_job.calls == []

    # Preview counts after changing only size/quality, not after changing content.
    ws.spec_path("tiny").write_text(yaml.safe_dump({**TINY, "num_frames": 50, "render": {"samples": 128}}))
    assert data(call(ws, "workspace_info"))["specs"][0]["previewed"] is True
    ws.spec_path("tiny").write_text(yaml.safe_dump({**TINY, "seed": 99}))
    r = call(ws, "start_generation", {"spec_name": "tiny", "user_approved": True})
    assert r.is_error and "no preview" in text(r)
    assert fake_job.calls == []


def test_start_generation_unknown_spec(ws):
    r = call(ws, "start_generation", {"spec_name": "nope", "user_approved": True})
    assert r.is_error and "no spec named" in text(r)


def test_start_status_cancel_job(ws, fake_job):
    fake_job.script = (
        "import json, time; print(json.dumps({'type': 'render_start', 'images': 3, 'frames': 3}), flush=True);"
        " time.sleep(60)"
    )
    ws.spec_path("tiny").write_text(TINY_YAML)
    mark_previewed(ws, "tiny")

    async def flow(c):
        started = data(await c.call_tool("start_generation",
                                         {"spec_name": "tiny", "user_approved": True, "num_frames": 3}))
        again = await c.call_tool("start_generation", {"spec_name": "tiny", "user_approved": True})
        listed = data(await c.call_tool("job_status", {}))
        one = data(await c.call_tool("job_status", {"job_id": started["id"]}))
        cancelled = data(await c.call_tool("cancel_job", {"job_id": started["id"]}))
        unknown = await c.call_tool("job_status", {"job_id": "nope"})
        return started, again, listed, one, cancelled, unknown

    started, again, listed, one, cancelled, unknown = run(ws, flow)
    assert started["state"] == "running"
    assert started["dataset"] == str(ws.root / "datasets" / "tiny")
    cmd = fake_job.calls[0]
    assert cmd[cmd.index("generate") + 1] == str(ws.root / "tiny.yaml")
    assert cmd[cmd.index("--frames") + 1] == "3"
    assert again.is_error and "still running" in text(again)
    assert [j["id"] for j in listed["jobs"]] == [started["id"]]
    assert one["state"] == "running"
    assert cancelled["state"] == "cancelled"
    assert unknown.is_error and "no job" in text(unknown)


# --------------------------------------------------------------- assets
def test_inspect_asset_refuses_outside(ws, tmp_path):
    outside = tmp_path / "secret.stl"
    trimesh.creation.box(extents=(1, 1, 1)).export(outside)
    for path in (str(outside), "../secret.stl"):
        r = call(ws, "inspect_asset", {"path": path})
        assert r.is_error and "outside the workspace" in text(r)


def test_inspect_asset_missing_file(ws):
    r = call(ws, "inspect_asset", {"path": "assets/nope.stl"})
    assert r.is_error and "no such file" in text(r)


# --------------------------------------------------------------- review
def make_dataset(root, n_images=4):
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    images, anns = [], []
    for i in range(n_images):
        h, w = 48, 64
        name = f"{i:06d}_{'top' if i % 2 == 0 else 'wrist'}.png"
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(root / "images" / name)
        images.append({"id": i + 1, "file_name": name, "width": w, "height": h, "frame": i // 2,
                       "camera": "top" if i % 2 == 0 else "wrist"})
        if i == n_images - 1:
            continue  # one image without targets
        for k, (y, x, s, cat) in enumerate([(2, 2, 4, 1), (10, 10, 36, 2)]):
            m = np.zeros((h, w), dtype=bool)
            m[y:y + s, x:x + s] = True
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": cat,
                         "bbox": [x, y, s, s], "area": int(m.sum()), "iscrowd": 0,
                         "segmentation": rle_encode(m)})
    (root / "annotations").mkdir()
    (root / "annotations" / "coco.json").write_text(json.dumps({
        "images": images, "annotations": anns,
        "categories": [{"id": 1, "name": "box"}, {"id": 2, "name": "sphere"}, {"id": 3, "name": "unused"}],
    }))


def test_dataset_summary(ws):
    make_dataset(ws.root / "datasets" / "hand")
    r = call(ws, "dataset_summary", {"name": "hand", "samples": 2})
    s = data(r)
    assert s["images"] == 4
    assert s["images_per_camera"] == {"top": 2, "wrist": 2}
    assert s["annotations"] == 6
    assert s["per_category"] == {"box": 3, "sphere": 3, "unused": 0}
    assert s["object_size_pixels"] == {"small(<32^2)": 3, "medium": 3, "large(>=96^2)": 0}
    assert s["images_without_targets"] == 1
    imgs = [c for c in r.content if isinstance(c, ImageContent)]
    assert len(imgs) == 2 and all(c.mime_type == "image/png" for c in imgs)


def test_dataset_summary_missing(ws):
    r = call(ws, "dataset_summary", {"name": "nope"})
    assert r.is_error and "no finished dataset" in text(r)
    (ws.root / "datasets" / "partial" / "images").mkdir(parents=True)
    assert call(ws, "dataset_summary", {"name": "partial"}).is_error


def test_dataset_summary_invalid_name_message(ws):
    r = call(ws, "dataset_summary", {"name": "../escape"})
    assert r.is_error
    assert "invalid dataset name" in text(r)


def test_dataset_summary_by_spec_name(ws):
    ws.spec_path("tiny").write_text(yaml.safe_dump({**TINY, "output_dir": "datasets/custom_out"}))
    make_dataset(ws.root / "datasets" / "custom_out", n_images=2)
    s = data(call(ws, "dataset_summary", {"name": "tiny", "samples": 0}))
    assert s["dataset"] == str(ws.root / "datasets" / "custom_out")
    assert s["images"] == 2


# --------------------------------------------------------------- blender
def _have_bpy() -> bool:
    try:
        import bpy  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.blender
@pytest.mark.skipif(not _have_bpy(), reason="bpy not importable")
def test_preview_generate_summary_end_to_end(ws):
    async def flow(c):
        saved = data(await c.call_tool("save_spec", {"name": "tiny", "spec_yaml": TINY_YAML}))
        assert saved["previewed"] is False
        pv = await c.call_tool("render_preview", {"spec_name": "tiny", "frames": 1})
        assert not pv.is_error, text(pv)
        summary = json.loads(pv.content[0].text)
        assert summary["preview_images"] >= 1
        assert len([x for x in pv.content if isinstance(x, ImageContent)]) >= 1

        info = data(await c.call_tool("workspace_info", {}))
        assert info["specs"][0]["previewed"] is True

        job = data(await c.call_tool("start_generation", {"spec_name": "tiny", "user_approved": True}))
        deadline = time.time() + 180
        st = job
        while st["state"] == "running" and time.time() < deadline:
            await asyncio.sleep(1.0)
            st = data(await c.call_tool("job_status", {"job_id": job["id"]}))
        assert st["state"] == "finished", st
        assert st["result"]["images"] == 1

        ds = await c.call_tool("dataset_summary", {"name": "tiny", "samples": 1})
        assert not ds.is_error, text(ds)
        s = json.loads(ds.content[0].text)
        assert s["images"] == 1 and s["annotations"] >= 1
        assert any(isinstance(x, ImageContent) for x in ds.content)

    run(ws, flow)
