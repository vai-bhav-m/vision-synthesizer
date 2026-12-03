"""BOP writer: fake a finished dataset (no Blender) and check the bop/ tree."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

import synthesizer.writers.bop as bop
from synthesizer.assets import prepare_assets
from synthesizer.geometry import intrinsics_from_fov, look_at
from synthesizer.writers import finalize, image_stem

W, H = 80, 60
SIZES = {"cube": 0.06, "ball": 0.04}


def _bop_spec(spec_factory, **kw):
    return spec_factory(
        objects=[
            {"name": "cube", "category": "box", "source": {"primitive": "box"}, "size": SIZES["cube"]},
            {"name": "ball", "category": "sphere", "source": {"primitive": "sphere"}, "size": SIZES["ball"]},
        ],
        output={"formats": ["coco", "bop"], "min_visible_pixels": 5},
        **kw,
    )


def _pose(x, y, z, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


def _build(root, spec, n_frames=1):
    """Frames with: a cube, a ball above it (occluding it), a cube half out of view."""
    assets = prepare_assets(spec, root / "_assets")
    meshes = {}
    for name, info in assets.targets.items():
        import trimesh

        from synthesizer.assets import Y_UP_TO_Z_UP, _scene_mesh

        m = _scene_mesh(trimesh.load(str(info.path), force="scene"))
        m.apply_transform(Y_UP_TO_Z_UP)
        meshes[name] = (m, SIZES[name] / info.longest)
    for sub in ("images", "masks/instance", "depth", "_layouts"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    K = intrinsics_from_fov(60, W, H)
    c2w = look_at(np.array([0.0, -0.05, 0.5]), np.zeros(3))
    w2c = np.linalg.inv(c2w)
    for f in range(n_frames):
        objs = [  # (iid, asset, pose); far to near from the camera for painting
            (3, "cube", _pose(0.3, 0.0, 0.03, 0.3)),
            (1, "cube", _pose(0.0, 0.0, 0.03, 0.2 * f)),
            (2, "ball", _pose(0.025, 0.0, 0.12)),
        ]
        layout = {
            "index": f, "scene": f // 2, "view": f % 2,
            "objects": [
                *({"instance_id": i, "asset": a, "category": "box" if a == "cube" else "sphere",
                   "scale": [meshes[a][1]] * 3, "pose": p.tolist(), "material": {"mode": "keep"}}
                  for i, a, p in objs),
                {"instance_id": 0, "asset": "__prim_cylinder", "category": None, "scale": [0.05] * 3,
                 "pose": _pose(-0.5, 0, 0).tolist(), "material": {"mode": "keep"}},
            ],
            "cameras": [{"name": "cam", "resolution": [W, H], "K": K.tolist(), "cam2world": c2w.tolist()}],
            "lights": [], "environment": {}, "surface": {},
        }
        (root / "_layouts" / f"{f:06d}.json").write_text(json.dumps(layout))
        ids = np.zeros((H, W), np.uint16)
        for iid, a, p in objs:
            m, s = meshes[a]
            m2c = w2c @ p
            pts = (np.asarray(m.vertices) * s) @ m2c[:3, :3].T + m2c[:3, 3]
            ids[bop.rasterize_mask(pts, np.asarray(m.faces), K, W, H)] = iid
        stem = image_stem(f, "cam")
        Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(root / "images" / f"{stem}.png")
        Image.fromarray(ids).save(root / "masks/instance" / f"{stem}.png")
        Image.fromarray(np.full((H, W), 470, np.uint16)).save(root / "depth" / f"{stem}.png")
    return K, c2w


def _load(path):
    return json.loads(path.read_text())


def _png(path):
    return np.array(Image.open(path))


def test_bop_output(spec_factory, tmp_path):
    spec = _bop_spec(spec_factory)
    root = tmp_path / "ds"
    K, c2w = _build(root, spec)
    finalize(spec, root)
    out = root / "bop"

    # Models: mm, internal frame, one per ObjectSpec in spec order.
    info = _load(out / "models" / "models_info.json")
    assert set(info) == {"1", "2"}
    assert [info["1"][k] for k in ("size_x", "size_y", "size_z")] == pytest.approx([60, 60, 60], abs=1e-3)
    assert info["1"]["min_z"] == pytest.approx(-30, abs=1e-3)
    assert info["1"]["diameter"] == pytest.approx(60 * np.sqrt(3), rel=1e-4)
    assert max(info["2"][k] for k in ("size_x", "size_y", "size_z")) == pytest.approx(40, abs=1e-3)
    ply = (out / "models" / "obj_000001.ply").read_bytes()
    assert ply.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"element face 12\n" in ply

    cam = _load(out / "camera.json")
    assert (cam["width"], cam["height"], cam["depth_scale"]) == (W, H, 1.0)
    assert cam["fx"] == pytest.approx(K[0, 0])

    d = out / "train_pbr" / "000000"
    sc, sg, si = (_load(d / f) for f in ("scene_camera.json", "scene_gt.json", "scene_gt_info.json"))
    assert set(sc) == set(sg) == set(si) == {"0"}
    c = sc["0"]
    assert np.array(c["cam_K"]).reshape(3, 3) == pytest.approx(K)
    assert c["depth_scale"] == 1.0
    w2c = np.linalg.inv(c2w)
    assert c["cam_t_w2c"] == pytest.approx(w2c[:3, 3] * 1000)
    Rw = np.array(c["cam_R_w2c"]).reshape(3, 3)
    assert Rw @ Rw.T == pytest.approx(np.eye(3), abs=1e-6)

    # Every target is listed (the distractor is not), in layout order.
    gts = sg["0"]
    assert [g["obj_id"] for g in gts] == [1, 1, 2]
    layout = _load(root / "_layouts" / "000000.json")
    for g, o in zip(gts, layout["objects"]):
        R = np.array(g["cam_R_m2c"]).reshape(3, 3)
        assert R @ R.T == pytest.approx(np.eye(3), abs=1e-6)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
        m2c = w2c @ np.array(o["pose"])
        assert R == pytest.approx(m2c[:3, :3], abs=1e-7)
        assert g["cam_t_m2c"] == pytest.approx(m2c[:3, 3] * 1000, abs=1e-4)  # mm
        assert 300 < g["cam_t_m2c"][2] < 600

    infos = si["0"]
    for gi, inf in enumerate(infos):
        assert set(inf) == {"bbox_obj", "bbox_visib", "px_count_all", "px_count_valid",
                            "px_count_visib", "visib_fract"}
        assert 0.0 <= inf["visib_fract"] <= 1.0
        mask = _png(d / "mask" / f"000000_{gi:06d}.png") > 0
        visib = _png(d / "mask_visib" / f"000000_{gi:06d}.png") > 0
        assert mask.shape == visib.shape == (H, W)
        assert not (visib & ~mask).any()  # amodal ⊇ visible
        assert inf["px_count_visib"] == visib.sum()
        assert inf["px_count_valid"] == mask.sum()  # depth is valid everywhere
        assert inf["px_count_all"] >= mask.sum()
        assert inf["visib_fract"] == pytest.approx(inf["px_count_visib"] / inf["px_count_all"])
        ys, xs = np.nonzero(visib)
        assert inf["bbox_visib"] == [xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()]

    trunc, occluded, ball = infos
    assert ball["visib_fract"] == 1.0
    assert 0 < occluded["visib_fract"] < 1.0
    # The truncated cube runs past the right edge: px_count_all counts the off-image part.
    assert trunc["px_count_all"] > trunc["px_count_valid"]
    x, y, w, h = trunc["bbox_obj"]
    assert x + w >= W
    # bbox_obj of an untruncated object is the bbox of its amodal mask.
    m = _png(d / "mask" / "000000_000001.png") > 0
    ys, xs = np.nonzero(m)
    assert occluded["bbox_obj"] == [xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()]

    # Images and depth come along unchanged.
    stem = image_stem(0, "cam")
    assert (_png(d / "rgb" / "000000.png") == _png(root / "images" / f"{stem}.png")).all()
    assert (_png(d / "depth" / "000000.png") == 470).all()

    (entry,) = _load(out / "image_map.json")
    assert entry == {"chunk": 0, "im_id": 0, "frame": 0, "camera": "cam", "scene": 0, "view": 0,
                     "file_name": f"{stem}.png", "instance_ids": [3, 1, 2]}


def test_bop_chunking_and_rerun(spec_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(bop, "CHUNK_SIZE", 2)
    spec = _bop_spec(spec_factory)
    root = tmp_path / "ds"
    _build(root, spec, n_frames=3)
    finalize(spec, root)
    finalize(spec, root)  # re-runnable: the bop tree is rebuilt, not appended to
    tp = root / "bop" / "train_pbr"
    assert sorted(p.name for p in tp.iterdir()) == ["000000", "000001"]
    assert set(_load(tp / "000000" / "scene_gt.json")) == {"0", "1"}
    assert set(_load(tp / "000001" / "scene_gt.json")) == {"0"}
    assert sorted(p.name for p in (tp / "000001" / "rgb").iterdir()) == ["000000.png"]
    assert len(list((tp / "000001" / "mask").iterdir())) == 3
    imap = _load(root / "bop" / "image_map.json")
    assert [(e["chunk"], e["im_id"], e["frame"]) for e in imap] == [(0, 0, 0), (0, 1, 1), (1, 0, 2)]
    assert [(e["scene"], e["view"]) for e in imap] == [(0, 0), (0, 1), (1, 0)]


def test_bop_not_written_by_default(spec_factory, tmp_path):
    spec = spec_factory(output={"min_visible_pixels": 5})
    root = tmp_path / "ds"
    _build(root, _bop_spec(spec_factory))
    finalize(spec, root)
    assert not (root / "bop").exists()


def test_bop_rejects_size_range(spec_factory):
    with pytest.raises(ValueError, match="BOP output needs one fixed-size model"):
        spec_factory(
            objects=[{"name": "cube", "category": "box", "source": {"primitive": "box"}, "size": [0.04, 0.08]}],
            output={"formats": ["bop"]},
        )


def test_rasterize_mask_square():
    """A square spanning pixel centres 2..5 covers exactly a 4x4 block."""
    K = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1]])
    pts = np.array([[2.0, 2.0, 1], [6.0, 2.0, 1], [6.0, 6.0, 1], [2.0, 6.0, 1]])
    m = bop.rasterize_mask(pts, np.array([[0, 1, 2], [0, 2, 3]]), K, 10, 10)
    expected = np.zeros((10, 10), bool)
    expected[2:6, 2:6] = True
    assert (m == expected).all()
    # Offset canvas: the same square shifted by (3, 1).
    m = bop.rasterize_mask(pts, np.array([[0, 1, 2], [0, 2, 3]]), K, 12, 12, (3, 1))
    assert (np.argwhere(m).min(0) == [3, 5]).all() and m.sum() == 16
    # Behind the camera: nothing.
    assert not bop.rasterize_mask(pts * [1, 1, -1], np.array([[0, 1, 2]]), K, 10, 10).any()
