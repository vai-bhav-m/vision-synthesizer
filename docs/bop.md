# BOP

Add `bop` to `output.formats` to also write the dataset in the
[BOP](https://bop.felk.cvut.cz) 6D-pose format, laid out like BlenderProc's
`train_pbr` split, so pose estimators that train on BOP data (and
[bop_toolkit](https://github.com/thodan/bop_toolkit)) can read it directly.

```yaml
objects:
  - name: bracket
    category: bracket
    source: {file: assets/bracket.stl, unit_scale: 0.001}
    # no size: keeps the CAD size; or a single value such as `size: 0.08`
output:
  formats: [coco, bop]
```

BOP needs exactly one 3D model per object, so every object must have a fixed
size: either no `size` (the file's own size) or a single value. A size range
is rejected by `synth validate`.

## Output

```
bop/
  models/obj_000001.ply        one model per entry in `objects`, in spec order
  models/models_info.json      diameter, min_x/y/z, size_x/y/z (mm)
  camera.json                  default camera (the first image's intrinsics)
  image_map.json               BOP (chunk, im_id) -> frame, camera, scene, view, file name,
                               and the instance id of each gt index
  train_pbr/000000/            1000 images per chunk, ordered by frame then camera
    rgb/000000.png             hardlink to images/ (copied if links aren't possible)
    depth/000000.png           uint16 millimetres, depth_scale 1.0
    mask/000000_000000.png     amodal mask: the whole silhouette, occluded parts included
    mask_visib/000000_000000.png  visible part only
    scene_camera.json          cam_K, depth_scale, cam_R_w2c, cam_t_w2c
    scene_gt.json              cam_R_m2c, cam_t_m2c, obj_id per object
    scene_gt_info.json         bbox_obj, bbox_visib, px_count_*, visib_fract
```

Conventions:

- **obj_id** is the object's position in `objects` plus one. Distractors
  and the bin are not listed.
- **Units** are millimetres for models, translations and depth.
- **Model frame**: the canonical asset frame Synthesizer uses everywhere
  (Z up, origin at the bounding-box centre), scaled to the size it was
  rendered at. It is not the original file's origin.
- **scene_gt** lists every target in the frame, including ones that are
  fully occluded or out of view; filter on `visib_fract` in
  `scene_gt_info.json`.
- A BOP chunk is not a physics scene; with `views_per_scene > 1`,
  `image_map.json` says which images share a scene.
- `scene_gt_info` follows bop_toolkit's `calc_gt_info.py` (truncated parts
  count in `px_count_all` and `bbox_obj`; boxes are `[-1, -1, -1, -1]` when
  nothing is visible). The visible mask comes from the renderer's instance
  ids, not from bop_toolkit's depth test with a 15 mm tolerance, so for
  objects resting closely behind others `visib_fract` can be a little lower
  than bop_toolkit would compute.
- Object symmetries are not written to `models_info.json`; add them yourself
  if your method needs them.
