"""Image-to-3D client against the reference server (MockEngine) on localhost."""

from __future__ import annotations

import importlib.util
import io
import json
import socket
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from synthesizer.image_to_3d import ImageTo3DClient, ImageTo3DError, image_to_3d

SERVER_PY = Path(__file__).resolve().parents[1] / "services" / "sam3d_server" / "server.py"


def _load_server_module():
    spec = importlib.util.spec_from_file_location("sam3d_reference_server", SERVER_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


srv = _load_server_module()


def _start(token=None, **kw):
    httpd = srv.make_server(srv.MockEngine(grid=16), "127.0.0.1", 0, token=token, quiet=True, **kw)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    host, port = httpd.server_address[:2]
    return httpd, f"http://{host}:{port}"


@pytest.fixture
def server():
    httpd, url = _start()
    yield url
    httpd.shutdown()
    httpd.server_close()
    httpd.app.stop()


@pytest.fixture
def auth_server():
    httpd, url = _start(token="s3cret")
    yield url
    httpd.shutdown()
    httpd.server_close()
    httpd.app.stop()


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _photo_and_mask(tmp_path: Path):
    """An 80x60 'photo' with a red 40x20 rectangle (wide, short) and its mask."""
    rgb = np.full((60, 80, 3), 30, np.uint8)
    rgb[20:40, 20:60] = (200, 30, 30)
    mask = np.zeros((60, 80), np.uint8)
    mask[20:40, 20:60] = 255
    img_p, mask_p = tmp_path / "photo.jpg", tmp_path / "mask.png"
    Image.fromarray(rgb).save(img_p)
    Image.fromarray(mask).save(mask_p)
    return img_p, mask_p, rgb, mask


def test_info(server):
    info = ImageTo3DClient(server).info()
    assert info["api_version"] == "1"
    assert info["engine"] == "mock"
    assert info["model"]["id"]
    assert info["licence"]
    caps = info["capabilities"]
    assert caps["accepts_mask"] is True
    assert caps["can_segment"] == []
    assert "glb" in caps["output_formats"]
    assert caps["max_image_px"] > 0


def test_health_needs_no_auth(auth_server):
    with urllib.request.urlopen(auth_server + "/v1/health", timeout=5) as r:
        assert json.load(r)["ok"] is True


def test_round_trip_with_explicit_mask(server, tmp_path):
    img_p, mask_p, _, _ = _photo_and_mask(tmp_path)
    out = tmp_path / "assets" / "thing.glb"
    seen = []
    prov = image_to_3d(img_p, out, mask=mask_p, options={"seed": 3}, url=server, poll_s=0.05,
                       timeout_s=20, on_progress=lambda p, m: seen.append(p))
    assert out.is_file()
    mesh = trimesh.load(out, force="mesh")
    assert len(mesh.faces) > 0
    assert mesh.visual.kind == "vertex"  # coloured from the photo
    mesh.merge_vertices(merge_tex=True, merge_norm=True)  # per-cell colours split seams
    assert mesh.is_watertight and mesh.volume > 0
    ext = mesh.bounds[1] - mesh.bounds[0]
    assert ext[0] == pytest.approx(1.0, abs=1e-5)  # longest side normalised to 1
    assert ext[0] / ext[1] == pytest.approx(2.0, rel=0.05)  # 40x20 aspect kept, Y up
    assert np.allclose(mesh.bounds.mean(axis=0), 0, atol=1e-5)

    sidecar = Path(str(out) + ".json")
    assert sidecar.is_file()
    side = json.loads(sidecar.read_text())
    assert side == prov
    assert side["server_url"] == server
    assert side["model"]["id"] == "mock/extruded-silhouette"
    assert side["licence"]
    assert side["scale_known"] is False
    assert side["units"] == "normalized"
    assert side["up_axis"] == "+Y"
    assert side["options"]["seed"] == 3
    assert side["mask_source"] == "explicit"
    import hashlib

    assert side["input_image"]["sha1"] == hashlib.sha1(img_p.read_bytes()).hexdigest()
    assert seen and seen[-1] == 1.0


def test_alpha_channel_becomes_mask(server, tmp_path):
    rgba = np.zeros((50, 50, 4), np.uint8)
    rgba[..., :3] = 90
    rgba[10:40, 20:30, 3] = 255  # tall thin object: 10 wide x 30 high
    p = tmp_path / "cutout.png"
    Image.fromarray(rgba, "RGBA").save(p)
    out = tmp_path / "cutout.glb"
    prov = image_to_3d(p, out, url=server, poll_s=0.05, timeout_s=20)
    mesh = trimesh.load(out, force="mesh")
    ext = mesh.bounds[1] - mesh.bounds[0]
    assert ext[1] == pytest.approx(1.0, abs=1e-5)
    assert ext[1] / ext[0] == pytest.approx(3.0, rel=0.1)
    assert prov["result"]["mask_bbox_px"] == [20, 10, 30, 40]


def test_no_mask_and_server_cannot_segment(server, tmp_path):
    img_p, _, _, _ = _photo_and_mask(tmp_path)
    with pytest.raises(ImageTo3DError) as ei:
        image_to_3d(img_p, tmp_path / "x.glb", url=server)
    assert ei.value.code == "mask_required"
    assert "mask" in str(ei.value)


def test_auth_failure(auth_server, tmp_path, monkeypatch):
    monkeypatch.delenv("SYNTH_IMAGE_TO_3D_TOKEN", raising=False)
    with pytest.raises(ImageTo3DError) as ei:
        ImageTo3DClient(auth_server).info()
    assert ei.value.status == 401
    assert "SYNTH_IMAGE_TO_3D_TOKEN" in str(ei.value)
    with pytest.raises(ImageTo3DError) as ei:
        ImageTo3DClient(auth_server, token="wrong").info()
    assert ei.value.status == 401


def test_auth_from_env(auth_server, tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTH_IMAGE_TO_3D_URL", auth_server)
    monkeypatch.setenv("SYNTH_IMAGE_TO_3D_TOKEN", "s3cret")
    img_p, mask_p, _, _ = _photo_and_mask(tmp_path)
    prov = image_to_3d(img_p, tmp_path / "a.glb", mask=mask_p, poll_s=0.05, timeout_s=20)
    assert prov["server_url"] == auth_server


def test_failed_job_is_surfaced(server, tmp_path):
    img_p, mask_p, _, _ = _photo_and_mask(tmp_path)
    with pytest.raises(ImageTo3DError) as ei:
        image_to_3d(img_p, tmp_path / "f.glb", mask=mask_p, url=server, poll_s=0.05, timeout_s=20,
                    options={"extra": {"fail": "CUDA out of memory"}})
    assert ei.value.code == "engine_error"
    assert "CUDA out of memory" in str(ei.value)
    assert ei.value.job_id
    assert not (tmp_path / "f.glb").exists()


def test_job_timeout(server, tmp_path):
    img_p, mask_p, _, _ = _photo_and_mask(tmp_path)
    with pytest.raises(ImageTo3DError) as ei:
        image_to_3d(img_p, tmp_path / "t.glb", mask=mask_p, url=server, poll_s=0.05, timeout_s=0.3,
                    options={"extra": {"delay_s": 3}})
    assert ei.value.code == "timeout"
    assert ei.value.job_id in str(ei.value)
    ImageTo3DClient(server).cancel(ei.value.job_id)


def test_unknown_option_rejected(server, tmp_path):
    img_p, mask_p, _, _ = _photo_and_mask(tmp_path)
    with pytest.raises(ImageTo3DError) as ei:
        ImageTo3DClient(server).submit(img_p, mask=mask_p, options={"bogus": 1})
    assert ei.value.status == 400


def test_mask_size_mismatch(server, tmp_path):
    img_p, _, _, _ = _photo_and_mask(tmp_path)
    with pytest.raises(ImageTo3DError) as ei:
        ImageTo3DClient(server).submit(img_p, mask=_png(np.full((10, 10), 255, np.uint8)))
    assert ei.value.code == "bad_mask"


def test_result_before_ready_and_delete(server, tmp_path):
    img_p, mask_p, _, _ = _photo_and_mask(tmp_path)
    c = ImageTo3DClient(server)
    jid = c.submit(img_p, mask=mask_p, options={"extra": {"delay_s": 1}})
    with pytest.raises(ImageTo3DError) as ei:
        c.result(jid, tmp_path / "r.glb")
    assert ei.value.code == "not_ready"
    assert c.cancel(jid)["state"] in ("cancelled", "cancelling")
    with pytest.raises(ImageTo3DError) as ei:
        c.status("nope")
    assert ei.value.status == 404


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_connection_refused_message():
    url = f"http://127.0.0.1:{_free_port()}"
    with pytest.raises(ImageTo3DError) as ei:
        ImageTo3DClient(url, timeout=2).info()
    assert ei.value.code == "connection"
    assert "Is your SAM 3D server running" in str(ei.value)


@pytest.mark.parametrize("bad", ["not a url", "ftp://host/x", "localhost:8765"])
def test_bad_url(bad):
    with pytest.raises(ImageTo3DError) as ei:
        ImageTo3DClient(bad)
    assert ei.value.code == "bad_url"


def test_missing_url(monkeypatch):
    monkeypatch.delenv("SYNTH_IMAGE_TO_3D_URL", raising=False)
    with pytest.raises(ImageTo3DError) as ei:
        ImageTo3DClient()
    assert "SYNTH_IMAGE_TO_3D_URL" in str(ei.value)


def test_not_an_api_server(server):
    # a URL whose /v1/... routes 404 with the server's own JSON error is still
    # reported cleanly
    with pytest.raises(ImageTo3DError) as ei:
        ImageTo3DClient(server)._json("GET", "/nothing-here")
    assert ei.value.status == 404


def test_glb_writer_without_colors():
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    data = srv.write_glb(pos, np.array([0, 1, 2], np.uint32))
    mesh = trimesh.load(io.BytesIO(data), file_type="glb", force="mesh")
    assert len(mesh.faces) == 1


# ------------------------------------------------------------ app wiring
def test_rescale_glb(server, tmp_path):
    import trimesh

    from synthesizer.image_to_3d import image_to_3d, rescale_glb

    img, mask, *_ = _photo_and_mask(tmp_path)
    out = tmp_path / "part.glb"
    image_to_3d(img, out, mask=mask, url=server, poll_s=0.05)
    meta = rescale_glb(out, 0.08)
    assert meta["scale_known"] and meta["units"] == "m"
    assert max(trimesh.load(str(out), force="scene").extents) == pytest.approx(0.08, rel=1e-4)
    assert json.loads((tmp_path / "part.glb.json").read_text())["scale_known"] is True


def test_cli_image_to_3d(server, tmp_path, capsys):
    import trimesh

    from synthesizer.cli import main

    img, mask, *_ = _photo_and_mask(tmp_path)
    out = tmp_path / "cli.glb"
    main(["image-to-3d", str(img), "--mask", str(mask), "--out", str(out), "--url", server, "--size", "0.05"])
    assert max(trimesh.load(str(out), force="scene").extents) == pytest.approx(0.05, rel=1e-4)
    assert "wrote" in capsys.readouterr().out


def test_mcp_create_asset_from_image(server, tmp_path, monkeypatch):
    import asyncio

    from mcp.client import Client

    from synthesizer.mcp_server import build_server
    from synthesizer.workspace import Workspace

    monkeypatch.setenv("SYNTH_IMAGE_TO_3D_URL", server)
    ws = Workspace(tmp_path / "ws")
    img, mask, *_ = _photo_and_mask(ws.root / "assets")

    async def call(args):
        async with Client(build_server(ws)) as c:
            return await c.call_tool("create_asset_from_image", args)

    res = asyncio.run(call({"image_path": "assets/photo.jpg", "mask_path": "assets/mask.png",
                            "name": "widget", "size_m": 0.1}))
    assert not res.is_error, res
    body = json.loads(res.content[0].text)
    assert body["asset"] == "assets/widget.glb" and body["scale_known"] is True
    assert (ws.root / "assets" / "widget.glb").is_file()
    again = asyncio.run(call({"image_path": "assets/photo.jpg", "mask_path": "assets/mask.png", "name": "widget"}))
    assert again.is_error  # never overwrites
    outside = asyncio.run(call({"image_path": str(tmp_path / "nope.jpg"), "name": "x"}))
    assert outside.is_error  # outside the workspace


# --------------------------------------------------------------------------- #
# SAM 3D frame="camera" pose math (checked against upstream f91db411 conventions)
# --------------------------------------------------------------------------- #

def _to_cam(vertices, pose):
    import numpy as np
    return srv.Sam3dEngine._object_to_gltf_camera(srv.Sam3dEngine, np, vertices, pose)


def test_camera_frame_identity_pose_only_changes_axes():
    import numpy as np
    pose = {"rotation_wxyz": [1, 0, 0, 0], "translation": [0, 0, 0], "scale": [1, 1, 1]}
    # GLB (Y-up) (1,2,3) -> upstream Z-up local (1,-3,2) -> PyTorch3D cam -> glTF cam (flip X, Z)
    np.testing.assert_allclose(_to_cam([[1.0, 2.0, 3.0]], pose), [[-1.0, -3.0, -2.0]])


def test_camera_frame_matches_upstream_composition():
    import numpy as np
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(0)
    p_zup = rng.uniform(-0.5, 0.5, (50, 3))  # upstream local frame (Gaussians / pre-export mesh)
    glb = p_zup @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # postprocessing_utils.py:666
    q_xyzw = Rotation.random(random_state=1).as_quat()
    wxyz = [q_xyzw[3], *q_xyzw[:3]]
    s, t = 0.37, np.array([0.1, -0.2, 2.5])
    # compose_transform: Transform3d().scale(s).rotate(R).translate(t), row vectors
    p3d = (p_zup * s) @ Rotation.from_quat(q_xyzw).as_matrix() + t
    expected = p3d * [-1, 1, -1]  # PyTorch3D camera (X left, Z fwd) -> glTF camera (X right, -Z fwd)

    pose = {"rotation_wxyz": wxyz, "translation": t.tolist(), "scale": [s] * 3}
    np.testing.assert_allclose(_to_cam(glb, pose), expected, atol=1e-12)
    # the pose head's quaternion is not normalised; quaternion_to_matrix is scale-invariant
    pose["rotation_wxyz"] = [1.7 * c for c in wxyz]
    np.testing.assert_allclose(_to_cam(glb, pose), expected, atol=1e-12)
    # the result is in front of the glTF camera (it looks down -Z)
    assert (_to_cam(glb, pose)[:, 2] < 0).all()
