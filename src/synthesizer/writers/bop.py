"""BOP 6D-pose format (https://bop.felk.cvut.cz), laid out like BlenderProc's train_pbr.

Written to ``<dataset>/bop/``::

    models/obj_000001.ply             one model per ObjectSpec (spec order, obj_id = index + 1),
                                      millimetres, our object frame (Z up, origin at the bbox
                                      centre), already scaled to the rendered size
    models/models_info.json           diameter, min_x/y/z, size_x/y/z per obj_id (mm)
    camera.json                       a default camera (the first image's); per-image K is
                                      in scene_camera.json
    image_map.json                    BOP (chunk, im_id) -> our (frame, camera, scene, view,
                                      file_name) and the instance id behind each gt_idx
    train_pbr/000000/                 chunks of CHUNK_SIZE images, ordered by (frame, camera)
        rgb/000000.png                hardlink (or copy) of images/<stem>.png
        depth/000000.png              uint16 mm along the camera Z axis (depth_scale 1.0)
        mask/000000_000000.png        amodal mask of gt_idx 0 (model rasterised alone)
        mask_visib/000000_000000.png  visible mask of gt_idx 0 (from masks/instance)
        scene_camera.json             cam_K, depth_scale, cam_R_w2c, cam_t_w2c (mm)
        scene_gt.json                 cam_R_m2c (row-major), cam_t_m2c (mm), obj_id
        scene_gt_info.json            bbox_obj, bbox_visib, px_count_*, visib_fract

Every target of the frame is listed in scene_gt (occluded or out of view
ones too), distractors and the bin are not. scene_gt_info follows
bop_toolkit's scripts/calc_gt_info.py: the amodal silhouette is measured on a
canvas three times the image size (so truncated parts count in px_count_all
and bbox_obj), bbox is [x, y, max - min, max - min], and both boxes are
[-1, -1, -1, -1] when nothing is visible. Unlike calc_gt_info, the visible
mask comes from the renderer's instance ids rather than a depth test; the
amodal mask is the union of the rasterised model and the visible mask, so
mask ⊇ mask_visib always holds. Pixel centres are at (i + 0.5, j + 0.5),
which is how Blender (and OpenGL) interpret our K.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from ..spec import DatasetSpec

CHUNK_SIZE = 1000
_GRID_BUDGET = 1 << 22  # pixels evaluated at once by the batched rasteriser
_MAX_BATCHED = 128  # triangles with a bigger pixel bbox are rasterised one by one


# --------------------------------------------------------------------- models
def _load_asset_mesh(spec: DatasetSpec, root: Path, name: str) -> trimesh.Trimesh:
    """The canonical asset in the internal frame (metres, Z up, bbox-centred)."""
    from ..assets import Y_UP_TO_Z_UP, _scene_mesh, prepare_assets

    glb = root / "_assets" / f"{name}.glb"
    if not glb.is_file():  # e.g. the cache was cleaned; rebuild it
        glb = prepare_assets(spec, root / "_assets").targets[name].path
    mesh = _scene_mesh(trimesh.load(str(glb), force="scene"))
    mesh.apply_transform(Y_UP_TO_Z_UP)
    return mesh


def _object_scale(spec_obj, mesh: trimesh.Trimesh, layouts: dict[int, dict]) -> float:
    """The uniform scale the object was rendered at (identical in every frame)."""
    for layout in layouts.values():
        for o in layout["objects"]:
            if o["instance_id"] and o["asset"] == spec_obj.name:
                return float(o["scale"][0])
    if spec_obj.size is None:
        return 1.0
    return float(spec_obj.size[0]) / float(mesh.extents.max())


def _vertex_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    try:
        c = np.asarray(mesh.visual.to_color().vertex_colors)[:, :3]
        if c.shape == (len(mesh.vertices), 3):
            return c.astype(np.uint8)
    except Exception:  # textures that can't be sampled, odd visuals
        pass
    return np.full((len(mesh.vertices), 3), 128, np.uint8)


def write_ply(path: Path, vertices: np.ndarray, faces: np.ndarray,
              normals: np.ndarray, colors: np.ndarray) -> None:
    """Binary little-endian PLY that bop_toolkit's inout.load_ply reads."""
    n, f = len(vertices), len(faces)
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment synthesizer BOP model, units: mm\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {f}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    v = np.zeros(n, dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
    v["p"], v["n"], v["c"] = vertices, normals, colors
    fa = np.zeros(f, dtype=[("k", "u1"), ("i", "<i4", 3)])
    fa["k"], fa["i"] = 3, faces
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(v.tobytes())
        fh.write(fa.tobytes())


def _diameter(points: np.ndarray) -> float:
    try:
        points = trimesh.convex.convex_hull(points).vertices
    except Exception:
        pass
    best = 0.0
    for i in range(0, len(points), 1024):
        d = np.linalg.norm(points[i:i + 1024, None, :] - points[None, :, :], axis=-1)
        best = max(best, float(d.max()))
    return best


def _model_info(v: np.ndarray) -> dict:
    lo, hi = v.min(axis=0), v.max(axis=0)
    return {
        "diameter": _diameter(v),
        "min_x": float(lo[0]), "min_y": float(lo[1]), "min_z": float(lo[2]),
        "size_x": float(hi[0] - lo[0]), "size_y": float(hi[1] - lo[1]), "size_z": float(hi[2] - lo[2]),
    }


# ----------------------------------------------------------------- rasteriser
def rasterize_mask(pts_cam: np.ndarray, faces: np.ndarray, K: np.ndarray,
                   width: int, height: int, offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Silhouette of a triangle mesh given in camera coordinates (OpenCV axes).

    Returns a (height, width) bool mask; canvas pixel (r, c) is image pixel
    (r - offset[1], c - offset[0]) and is covered when its centre lies in a
    triangle. Triangles touching the plane z <= 1e-6 are skipped.
    """
    mask = np.zeros((height, width), bool)
    z = pts_cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * pts_cam[:, 0] / z + K[0, 1] * pts_cam[:, 1] / z + K[0, 2] + offset[0]
        v = K[1, 1] * pts_cam[:, 1] / z + K[1, 2] + offset[1]
    faces = faces[(z[faces] > 1e-6).all(axis=1)]
    if not len(faces):
        return mask
    tri = np.stack([u[faces], v[faces]], axis=-1)  # (F, 3, 2)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    keep = np.abs(area) > 1e-12
    tri, area = tri[keep], area[keep]
    flip = area < 0  # make every triangle counter-clockwise in (u, v)
    tri[flip] = tri[flip][:, [0, 2, 1]]
    # Pixel i is covered if its centre i + 0.5 is inside: i in [ceil(lo-.5), floor(hi-.5)].
    x0 = np.maximum(np.ceil(tri[..., 0].min(1) - 0.5), 0)
    x1 = np.minimum(np.floor(tri[..., 0].max(1) - 0.5), width - 1)
    y0 = np.maximum(np.ceil(tri[..., 1].min(1) - 0.5), 0)
    y1 = np.minimum(np.floor(tri[..., 1].max(1) - 0.5), height - 1)
    ok = (x1 >= x0) & (y1 >= y0)
    tri, x0, x1, y0, y1 = tri[ok], x0[ok].astype(int), x1[ok].astype(int), y0[ok].astype(int), y1[ok].astype(int)
    span = np.maximum(x1 - x0, y1 - y0) + 1
    size = 1
    while len(tri) and size <= _MAX_BATCHED:
        sel = span <= size
        if sel.any():
            _raster_batch(mask, tri[sel], x0[sel], y0[sel], x1[sel], y1[sel], size)
            tri, x0, x1, y0, y1, span = (t[~sel] for t in (tri, x0, x1, y0, y1, span))
        size *= 2
    for k in range(len(tri)):  # the few big triangles: one at a time, in row strips
        rows = max(1, _GRID_BUDGET // (x1[k] - x0[k] + 1))
        for ys in range(y0[k], y1[k] + 1, rows):
            ye = min(ys + rows - 1, y1[k])
            _raster_batch(mask, tri[k:k + 1], x0[k:k + 1], np.array([ys]), x1[k:k + 1],
                          np.array([ye]), (x1[k] - x0[k] + 1, ye - ys + 1))
    return mask


def _raster_batch(mask, tri, x0, y0, x1, y1, size) -> None:
    """Rasterise triangles whose pixel bbox fits in a size (int or (w, h)) grid, in batches."""
    sw, sh = (size, size) if np.isscalar(size) else size
    gx, gy = np.meshgrid(np.arange(sw), np.arange(sh))
    gx, gy = gx.ravel(), gy.ravel()
    step = max(1, _GRID_BUDGET // (sw * sh))
    for s in range(0, len(tri), step):
        t = tri[s:s + step]
        px = x0[s:s + step, None] + gx  # (T, size*size)
        py = y0[s:s + step, None] + gy
        inside = (px <= x1[s:s + step, None]) & (py <= y1[s:s + step, None])
        cx, cy = px + 0.5, py + 0.5
        for i, j in ((0, 1), (1, 2), (2, 0)):
            ax, ay = t[:, i, 0:1], t[:, i, 1:2]
            bx, by = t[:, j, 0:1], t[:, j, 1:2]
            inside &= (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) >= 0
        mask[py[inside], px[inside]] = True


# --------------------------------------------------------------------- output
def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _bbox(mask: np.ndarray, off: tuple[int, int] = (0, 0)) -> list[int]:
    ys, xs = np.nonzero(mask)
    x, y = int(xs.min()) - off[0], int(ys.min()) - off[1]
    return [x, y, int(xs.max()) - off[0] - x, int(ys.max()) - off[1] - y]


def _save_json(path: Path, d: dict) -> None:
    """One line per image, like bop_toolkit's save_json."""
    with open(path, "w") as f:
        f.write("{\n" + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in d.items()) + "\n}\n")


def _mask_png(mask: np.ndarray, path: Path) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def write_bop(spec: DatasetSpec, root: Path, records: list[dict]) -> dict:
    """Write ``root/bop`` from the finalize records and the layouts. Returns stats."""
    out = root / "bop"
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)

    layouts = {}
    for p in sorted((root / "_layouts").glob("*.json")):
        layout = json.loads(p.read_text())
        layouts[layout["index"]] = layout

    # Models: one per target ObjectSpec, in millimetres at the rendered scale.
    obj_ids, models, models_info = {}, {}, {}
    for i, o in enumerate(spec.objects):
        obj_id = i + 1
        mesh = _load_asset_mesh(spec, root, o.name)
        s = _object_scale(o, mesh, layouts)
        verts = np.asarray(mesh.vertices, float) * s * 1000.0
        faces = np.asarray(mesh.faces, np.int64)
        write_ply(out / "models" / f"obj_{obj_id:06d}.ply", verts, faces,
                  np.asarray(mesh.vertex_normals, float), _vertex_colors(mesh))
        models_info[str(obj_id)] = _model_info(verts)
        obj_ids[o.name], models[obj_id] = obj_id, (verts, faces)
    _save_json(out / "models" / "models_info.json", models_info)

    records = sorted(records, key=lambda r: r["frame"])  # stable: cameras keep spec order
    if records:
        r0 = records[0]
        K0 = np.asarray(r0["K"])
        (out / "camera.json").write_text(json.dumps({
            "cx": K0[0, 2], "cy": K0[1, 2], "fx": K0[0, 0], "fy": K0[1, 1],
            "width": r0["width"], "height": r0["height"], "depth_scale": 1.0,
        }, indent=2) + "\n")

    image_map, n_gt = [], 0
    for c0 in range(0, len(records), CHUNK_SIZE):
        chunk = c0 // CHUNK_SIZE
        d = out / "train_pbr" / f"{chunk:06d}"
        for sub in ("rgb", "depth", "mask", "mask_visib"):
            (d / sub).mkdir(parents=True)
        scene_camera, scene_gt, scene_gt_info = {}, {}, {}
        for im_id, rec in enumerate(records[c0:c0 + CHUNK_SIZE]):
            stem = Path(rec["file_name"]).stem
            layout = layouts[rec["frame"]]
            W, H = rec["width"], rec["height"]
            K = np.asarray(rec["K"], float)
            w2c = np.linalg.inv(np.asarray(rec["cam2world"], float))
            ids = np.array(Image.open(root / "masks/instance" / f"{stem}.png"))
            _link(root / "images" / rec["file_name"], d / "rgb" / f"{im_id:06d}.png")
            depth_png = root / "depth" / f"{stem}.png"
            if depth_png.is_file():
                _link(depth_png, d / "depth" / f"{im_id:06d}.png")
                depth = np.array(Image.open(depth_png))
            else:
                depth = np.zeros((H, W), np.uint16)

            scene_camera[str(im_id)] = {
                "cam_K": K.ravel().tolist(),
                "cam_R_w2c": w2c[:3, :3].ravel().tolist(),
                "cam_t_w2c": (w2c[:3, 3] * 1000.0).tolist(),
                "depth_scale": 1.0,
            }
            gts, infos, iids = [], [], []
            for o in layout["objects"]:
                if not o["instance_id"] or o["asset"] not in obj_ids:
                    continue
                gt_idx, obj_id = len(gts), obj_ids[o["asset"]]
                m2c = w2c @ np.asarray(o["pose"], float)
                R, t = m2c[:3, :3], m2c[:3, 3] * 1000.0
                gts.append({"cam_R_m2c": R.ravel().tolist(), "cam_t_m2c": t.tolist(), "obj_id": obj_id})
                iids.append(o["instance_id"])

                verts, faces = models[obj_id]
                large = rasterize_mask(verts @ R.T + t, faces, K, 3 * W, 3 * H, (W, H))
                visib = ids == o["instance_id"]
                large[H:2 * H, W:2 * W] |= visib
                amodal = large[H:2 * H, W:2 * W]
                px_all, px_visib = int(large.sum()), int(visib.sum())
                infos.append({
                    "bbox_obj": _bbox(large, (W, H)) if px_visib else [-1, -1, -1, -1],
                    "bbox_visib": _bbox(visib) if px_visib else [-1, -1, -1, -1],
                    "px_count_all": px_all,
                    "px_count_valid": int((depth[amodal] > 0).sum()),
                    "px_count_visib": px_visib,
                    "visib_fract": px_visib / px_all if px_all else 0.0,
                })
                _mask_png(amodal, d / "mask" / f"{im_id:06d}_{gt_idx:06d}.png")
                _mask_png(visib, d / "mask_visib" / f"{im_id:06d}_{gt_idx:06d}.png")
            scene_gt[str(im_id)], scene_gt_info[str(im_id)] = gts, infos
            n_gt += len(gts)
            image_map.append({
                "chunk": chunk, "im_id": im_id, "frame": rec["frame"], "camera": rec["camera"],
                "scene": layout.get("scene", layout["index"]), "view": layout.get("view", 0),
                "file_name": rec["file_name"], "instance_ids": iids,
            })
        _save_json(d / "scene_camera.json", scene_camera)
        _save_json(d / "scene_gt.json", scene_gt)
        _save_json(d / "scene_gt_info.json", scene_gt_info)

    (out / "image_map.json").write_text(json.dumps(image_map, indent=1) + "\n")
    return {"images": len(records), "objects": len(models), "gt": n_gt}
