"""Blender render worker. Runs *inside* Blender (or with the bpy module).

Usage (started by the host, not by hand):
    blender --background --factory-startup --python worker.py -- job.json
    python worker.py -- job.json            # with `pip install bpy`

It only uses the standard library, numpy (bundled with Blender) and bpy, and it
makes no random choices: every pose, colour and light comes from the layout
files written by the host.

For each camera it renders two passes:
  1. a one-sample "ID pass" with a tiny pixel filter: every material also writes
     (instance_id, view depth) to two shader AOVs, saved as an uncompressed float
     multilayer EXR and parsed with numpy, giving exact instance masks and depth
     with no anti-aliasing and no compositor dependency;
  2. the normal path-traced RGB image.
Both passes use the same materials, so Cycles keeps its synced scene between them
(a material override would rebuild all geometry twice per image).
"""

import json
import math
import struct
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")
GROUND_SIZE = 20.0
ID_PROP = "synth_id"
AOV_ID, AOV_DEPTH = "synth_id", "synth_depth"
CV_TO_BLENDER = Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))


def emit(**event):
    print("SYNTH_EVENT " + json.dumps(event), flush=True)


# ------------------------------------------------------------------ devices
def _cycles_prefs():
    return bpy.context.preferences.addons["cycles"].preferences


def _refresh(prefs):
    if hasattr(prefs, "refresh_devices"):
        prefs.refresh_devices()
    else:
        prefs.get_devices()


def list_devices():
    prefs = _cycles_prefs()
    gpus = {}
    for backend in GPU_BACKENDS:
        try:
            prefs.compute_device_type = backend
        except TypeError:  # backend not compiled into this Blender
            continue
        _refresh(prefs)
        names = [d.name for d in prefs.devices if d.type == backend]
        if names:
            gpus[backend] = names
    cpu = [d.name for d in prefs.devices if d.type == "CPU"]
    return {"gpu": gpus, "cpu": cpu[:1]}


def configure_device(scene, mode, preferred):
    scene.cycles.device = "CPU"
    if mode == "cpu":
        return {"device": "CPU"}
    prefs = _cycles_prefs()
    for backend in GPU_BACKENDS if preferred == "auto" else (preferred,):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        _refresh(prefs)
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return {"device": "GPU", "backend": backend, "names": [d.name for d in gpus]}
    if mode == "gpu":
        raise RuntimeError("render.device is 'gpu' but Blender found no usable GPU")
    return {"device": "CPU"}


# ---------------------------------------------------------------- materials
def _principled(mat):
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    raise RuntimeError(f"material {mat.name} has no Principled BSDF")


def new_material(name, color=(0.6, 0.6, 0.6)):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:  # Blender < 5 creates materials without nodes
        mat.use_nodes = True
    _principled(mat).inputs["Base Color"].default_value = (*color, 1.0)
    return mat


def set_principled(mat, color, roughness, metallic):
    bsdf = _principled(mat)
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic


def add_id_outputs(mat):
    """Give a material the two AOV outputs the ID pass reads; shading is untouched."""
    if not mat.node_tree:
        mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    if nodes.get(AOV_ID):
        return
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "OBJECT"
    attr.attribute_name = ID_PROP
    fac = next(o for o in attr.outputs if o.name in ("Fac", "Factor"))
    cam = nodes.new("ShaderNodeCameraData")
    for name, socket in ((AOV_ID, fac), (AOV_DEPTH, cam.outputs["View Z Depth"])):
        aov = nodes.new("ShaderNodeOutputAOV")
        aov.name = name
        aov.aov_name = name
        links.new(socket, aov.inputs["Value"])


def add_id_aovs(view_layer):
    for name in (AOV_ID, AOV_DEPTH):
        if name not in view_layer.aovs:
            aov = view_layer.aovs.add()
            aov.name, aov.type = name, "VALUE"


def _exr_header(data, pos):
    header = {}
    while data[pos] != 0:
        name_end = data.index(b"\0", pos)
        type_end = data.index(b"\0", name_end + 1)
        size = struct.unpack_from("<i", data, type_end + 1)[0]
        header[data[pos:name_end].decode()] = data[type_end + 5:type_end + 5 + size]
        pos = type_end + 5 + size
    return header, pos + 1


def _exr_channels(raw):
    channels, i = [], 0
    while raw[i] != 0:
        end = raw.index(b"\0", i)
        channels.append((raw[i:end].decode(), struct.unpack_from("<i", raw, end + 1)[0]))
        i = end + 17  # name\0, pixel type, pLinear + 3 reserved, x/y sampling
    return channels


def read_exr(path, parts):
    """Channels of an uncompressed 32-bit float scanline EXR, single- or multi-part
    (Blender 5 writes multilayer files as one part per pass). Returns (h, w) arrays, top
    row first. ``parts`` maps a key to a substring of exactly one channel name, e.g.
    {"alpha": ".Combined.A"}. Anything else (compressed, tiled, deep, half) raises.
    """
    data = Path(path).read_bytes()
    magic, version = struct.unpack_from("<ii", data, 0)
    multipart = bool(version & 0x1000)
    if magic != 20000630 or version & 0xA00:  # tiled or deep
        raise RuntimeError(f"unsupported EXR {path}")
    pos, headers = 8, []
    while True:
        header, pos = _exr_header(data, pos)
        headers.append(header)
        if not multipart or data[pos] == 0:
            pos += multipart  # the empty header that ends the list
            break
    layout = []  # per part: (channels, w, h, y0, offsets)
    for header in headers:
        if header["compression"][0] != 0:
            raise RuntimeError(f"EXR {path} is compressed")
        channels = _exr_channels(header["channels"])
        if any(ptype != 2 for _, ptype in channels):
            raise RuntimeError(f"EXR {path} has non-float channels")
        x0, y0, x1, y1 = struct.unpack("<iiii", header["dataWindow"])
        w, h = x1 - x0 + 1, y1 - y0 + 1
        offsets = np.frombuffer(data, "<u8", h, pos)  # uncompressed: one scanline per chunk
        pos += 8 * h
        layout.append((channels, w, h, y0, offsets))
    out = {}
    for key, part in parts.items():
        hits = [(p, c) for p, (chans, *_) in enumerate(layout) for c, (name, _) in enumerate(chans)
                if part in name]
        if len(hits) != 1:
            names = [name for chans, *_ in layout for name, _ in chans]
            raise RuntimeError(f"EXR {path}: no unique channel matching {part}: {names}")
        p, c = hits[0]
        chans, w, h, y0, offsets = layout[p]
        img = np.empty((h, w), np.float32)
        skip = 4 * multipart  # multipart chunks start with their part number
        for off in offsets:
            off = int(off) + skip
            y = struct.unpack_from("<i", data, off)[0] - y0
            img[y] = np.frombuffer(data, "<f4", w, off + 8 + 4 * w * c)
        out[key] = img
    return out


# ------------------------------------------------------------------- assets
def import_template(name, path):
    """Import a canonical glTF as one hidden mesh object at the origin."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"asset {name}: no meshes in {path}")
    bpy.context.view_layer.update()
    for o in meshes:  # bake each node's world transform into its own mesh
        mw = o.matrix_world.copy()
        o.parent = None
        o.data = o.data.copy()
        o.data.transform(mw)
        o.matrix_world = Matrix.Identity(4)
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    obj = meshes[0]
    for o in new:
        if o is not obj and o.name in bpy.data.objects:
            bpy.data.objects.remove(o)
    obj.name = f"template_{name}"
    if not obj.data.materials:
        obj.data.materials.append(new_material(f"default_{name}"))
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    obj.use_fake_user = True
    return obj


class Pool:
    """Reusable object instances per asset, created on demand."""

    def __init__(self, scene, templates):
        self.scene = scene
        self.templates = templates
        self.objects = {name: [] for name in templates}
        self.materials = {}

    def get(self, asset, k):
        objs = self.objects[asset]
        while len(objs) <= k:
            obj = self.templates[asset].copy()
            obj.name = f"{asset}_{len(objs)}"
            self.scene.collection.objects.link(obj)
            objs.append(obj)
        return objs[k]

    def own_material(self, obj):
        if obj.name not in self.materials:
            self.materials[obj.name] = new_material(f"mat_{obj.name}")
        return self.materials[obj.name]

    def hide_all(self):
        for objs in self.objects.values():
            for o in objs:
                o.hide_render = True


# -------------------------------------------------------------------- scene
class SceneRig:
    def __init__(self, scene, templates):
        self.scene = scene
        self.pool = Pool(scene, templates)
        self.lights = []
        self.images = {}
        self._build_ground()
        self._build_world()
        cam_data = bpy.data.cameras.new("synth_camera")
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.sensor_width = 36.0
        cam_data.clip_start = 0.005
        cam_data.clip_end = 100.0
        self.camera = bpy.data.objects.new("synth_camera", cam_data)
        scene.collection.objects.link(self.camera)
        scene.camera = self.camera

    def _image(self, path):
        if path not in self.images:
            self.images[path] = bpy.data.images.load(path, check_existing=True)
        return self.images[path]

    def _build_ground(self):
        bpy.ops.mesh.primitive_plane_add(size=GROUND_SIZE)
        self.ground = bpy.context.active_object
        self.ground.name = "synth_ground"
        mat = new_material("synth_ground")
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        coords = nodes.new("ShaderNodeTexCoord")
        self.ground_mapping = nodes.new("ShaderNodeMapping")
        self.ground_tex = nodes.new("ShaderNodeTexImage")
        links.new(coords.outputs["UV"], self.ground_mapping.inputs["Vector"])
        links.new(self.ground_mapping.outputs["Vector"], self.ground_tex.inputs["Vector"])
        self.ground.data.materials.append(mat)
        self.ground_mat = mat

    def _build_world(self):
        world = bpy.data.worlds.new("synth_world")
        if not world.node_tree:
            world.use_nodes = True
        self.scene.world = world
        nodes, links = world.node_tree.nodes, world.node_tree.links
        self.background = next(n for n in nodes if n.type == "BACKGROUND")
        coords = nodes.new("ShaderNodeTexCoord")
        self.env_mapping = nodes.new("ShaderNodeMapping")
        self.env_tex = nodes.new("ShaderNodeTexEnvironment")
        links.new(coords.outputs["Generated"], self.env_mapping.inputs["Vector"])
        links.new(self.env_mapping.outputs["Vector"], self.env_tex.inputs["Vector"])
        self.world = world

    # per-frame -----------------------------------------------------------
    def apply(self, layout):
        self.pool.hide_all()
        used = {}
        for o in layout["objects"]:
            k = used.get(o["asset"], 0)
            used[o["asset"]] = k + 1
            obj = self.pool.get(o["asset"], k)
            obj.hide_render = False
            obj.matrix_world = Matrix(o["pose"]) @ Matrix.Diagonal((*o["scale"], 1.0))
            obj[ID_PROP] = float(o["instance_id"])
            m = o["material"]
            if m["mode"] == "random":
                mat = self.pool.own_material(obj)
                set_principled(mat, m["base_color"], m["roughness"], m["metallic"])
                for slot in obj.material_slots:
                    slot.link = "OBJECT"
                    slot.material = mat
            else:
                for slot in obj.material_slots:
                    slot.link = "DATA"
        self._apply_surface(layout["surface"])
        self._apply_environment(layout["environment"])
        self._apply_lights(layout["lights"])

    def _apply_surface(self, s):
        mat = self.ground_mat
        bsdf = _principled(mat)
        links = mat.node_tree.links
        for link in list(bsdf.inputs["Base Color"].links):
            links.remove(link)
        set_principled(mat, s["color"], s["roughness"], 0.0)
        if s["texture"]:
            self.ground_tex.image = self._image(s["texture"])
            reps = GROUND_SIZE / s["tile_size"]
            self.ground_mapping.inputs["Scale"].default_value = (reps, reps, 1.0)
            links.new(self.ground_tex.outputs["Color"], bsdf.inputs["Base Color"])

    def _apply_environment(self, e):
        links = self.world.node_tree.links
        for link in list(self.background.inputs["Color"].links):
            links.remove(link)
        self.background.inputs["Strength"].default_value = e["strength"]
        if e["hdri"]:
            self.env_tex.image = self._image(e["hdri"])
            self.env_mapping.inputs["Rotation"].default_value = (0, 0, math.radians(e["rotation_deg"]))
            links.new(self.env_tex.outputs["Color"], self.background.inputs["Color"])
        else:
            self.background.inputs["Color"].default_value = (*e["color"], 1.0)

    def _apply_lights(self, lights):
        while len(self.lights) < len(lights):
            data = bpy.data.lights.new(f"synth_light_{len(self.lights)}", "AREA")
            obj = bpy.data.objects.new(data.name, data)
            obj.visible_camera = False  # light the scene, never appear in it
            self.scene.collection.objects.link(obj)
            self.lights.append(obj)
        for i, obj in enumerate(self.lights):
            obj.hide_render = i >= len(lights)
            if i >= len(lights):
                continue
            spec = lights[i]
            pos, target = Vector(spec["position"]), Vector(spec["target"])
            rot = (target - pos).to_track_quat("-Z", "Y")
            obj.matrix_world = Matrix.Translation(pos) @ rot.to_matrix().to_4x4()
            obj.data.energy = spec["power_w"]
            obj.data.size = spec["size"]
            obj.data.color = spec["color"]

    def set_camera(self, cam):
        w, h = cam["resolution"]
        K = cam["K"]
        fx, cx, cy = K[0][0], K[0][2], K[1][2]
        render = self.scene.render
        render.resolution_x, render.resolution_y = w, h
        data = self.camera.data
        data.lens = fx * data.sensor_width / w
        data.shift_x = (w / 2 - cx) / w
        data.shift_y = (cy - h / 2) / w
        self.camera.matrix_world = Matrix(cam["cam2world"]) @ CV_TO_BLENDER


# ------------------------------------------------------------------ passes
class Overrides:
    """Temporarily set attributes; restored in the order they were set."""

    def __init__(self, items):
        self.items = items
        self.saved = []

    def __enter__(self):
        # Read every original first: setting one (e.g. file_format) can change others.
        self.saved = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in self.items]
        for obj, attr, value in self.items:
            setattr(obj, attr, value)

    def __exit__(self, *exc):
        for obj, attr, value in self.saved:
            setattr(obj, attr, value)


def render_id_pass(scene, exr_path):
    img = scene.render.image_settings
    if hasattr(img, "media_type"):  # Blender >= 5: multilayer EXR is its own media type
        fmt = [(img, "media_type", "MULTI_LAYER_IMAGE"), (img, "file_format", "OPEN_EXR_MULTILAYER")]
    else:
        fmt = [(img, "file_format", "OPEN_EXR_MULTILAYER")]
    items = fmt + [
        (img, "color_mode", "RGBA"),
        (img, "color_depth", "32"),
        (img, "exr_codec", "NONE"),
        (scene.cycles, "samples", 1),
        (scene.cycles, "use_adaptive_sampling", False),
        (scene.cycles, "use_denoising", False),
        (scene.cycles, "max_bounces", 0),
        (scene.cycles, "filter_width", 0.01),
        (scene.render, "film_transparent", True),
    ]
    with Overrides(items):
        scene.render.filepath = exr_path
        bpy.ops.render.render(write_still=True)
    px = read_exr(exr_path, {"alpha": ".Combined.A", "id": f".{AOV_ID}.", "depth": f".{AOV_DEPTH}."})
    hit = px["alpha"] > 0.5
    ids = np.where(hit, np.rint(px["id"]), 0).clip(0, 65535).astype(np.uint16)
    depth = np.where(hit, px["depth"], 0.0).astype(np.float32)
    return ids, depth


def render_rgb(scene, path):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def add_sensor_noise(path, sigma, seed):
    """Add Gaussian noise (std in 8-bit grey levels) to a saved 8-bit PNG, in place."""
    path = str(Path(path).resolve())
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        px = np.empty(w * h * img.channels, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, img.channels)
        rng = np.random.default_rng(seed)
        rgb = np.rint(px[..., :3] * 255) + rng.normal(0.0, sigma, (h, w, 3))
        px[..., :3] = np.clip(np.rint(rgb), 0, 255) / 255
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


# --------------------------------------------------------------------- main
def setup(render_cfg):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    device = configure_device(scene, render_cfg["device"], render_cfg["gpu_backend"])
    scene.cycles.samples = render_cfg["samples"]
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = render_cfg["denoise"]
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    if device["device"] == "GPU" and hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True  # CPU denoising was ~1.1 s of a ~3.4 s image
    # keep synced scene data between the ID and RGB renders and across frames
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 100
    try:  # plain sRGB tone curve, closer to a real camera than Blender's AgX
        scene.view_settings.view_transform = "Standard"
    except TypeError:
        pass
    scene.render.use_file_extension = True
    img = scene.render.image_settings
    img.file_format, img.color_mode, img.color_depth = "PNG", "RGB", "8"
    return scene, device


def run_render(job):
    scene, device = setup(job["render"])
    emit(type="device", blender=bpy.app.version_string, **device)
    templates = {name: import_template(name, path) for name, path in job["assets"].items()}
    rig = SceneRig(scene, templates)
    add_id_aovs(bpy.context.view_layer)
    exr_path = str(Path(job["workdir"]) / "_id_pass.exr")
    total = sum(len(f["outputs"]) for f in job["frames"])
    done = 0
    for frame in job["frames"]:
        layout = json.loads(Path(frame["layout"]).read_text())
        rig.apply(layout)
        for mat in bpy.data.materials:  # idempotent; covers materials created this frame
            add_id_outputs(mat)
        for cam_i, cam in enumerate(layout["cameras"]):
            out = frame["outputs"][cam["name"]]
            t0 = time.time()
            rig.set_camera(cam)
            scene.cycles.seed = frame["index"]
            ids, depth = render_id_pass(scene, exr_path)
            render_rgb(scene, out["image"])
            if layout.get("sensor", {}).get("noise_sigma", 0) > 0:
                add_sensor_noise(out["image"], layout["sensor"]["noise_sigma"],
                                 layout["sensor"]["seed"] + cam_i)
            np.savez_compressed(out["raw"], ids=ids, depth=depth)
            done += 1
            emit(type="image_done", frame=frame["index"], camera=cam["name"],
                 seconds=round(time.time() - t0, 2), done=done, total=total)
    Path(exr_path).unlink(missing_ok=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    job = json.loads(Path(argv[0]).read_text())
    try:
        if job["mode"] == "devices":
            bpy.ops.wm.read_factory_settings(use_empty=True)
            emit(type="devices", blender=bpy.app.version_string, **list_devices())
        else:
            run_render(job)
    except Exception as e:
        traceback.print_exc()
        emit(type="error", message=str(e))
        sys.stdout.flush()
        sys.exit(1)


if __name__ == "__main__":
    main()
