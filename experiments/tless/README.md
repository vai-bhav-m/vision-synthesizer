# Does Synthesizer data help real-world detection? A T-LESS study

This experiment checks, on a public benchmark, whether images from Synthesizer make
instance-segmentation models better on **real** photos. Synthetic data is only useful
if it transfers to real cameras, so every model here is scored on real images it never
saw during training.

> **Status:** short answer: yes. With 200 real images, adding 10k Synthesizer images
> raises box AP by 27–36 points on all three models (3 seeds each), and Synthesizer data
> alone beats the 200 real images by 14–32. It still trails BlenderProc's PBR set with
> Mask R-CNN by 6–10 AP. Tables in [results.md](results.md) are regenerated from the run
> folders by `collect_results.py`; rows with n = 1 are early arms that were not repeated.
> See [learnings.md](learnings.md#19-with-vs-without-synthesizer-data-3-seeds-generation-time-on-an-idle-machine) and [Limitations](#limitations).

![Training images from each source next to real T-LESS test images](samples.jpg)

*Left to right: Synthesizer with no extra assets, Synthesizer with CC0 textures and HDRIs,
BOP's BlenderProc PBR images, real T-LESS test images (not used for training).*

## Questions

1. **Few real labels:** does a model trained on 200 real images plus Synthesizer data beat
   one trained on the 200 real images alone? This is the typical situation for a new part.
2. **No real labels:** how well does a model trained only on Synthesizer data do on real
   images?
3. **Against the standard:** how does Synthesizer compare with the BlenderProc PBR images
   that the BOP challenge provides for T-LESS?
4. **Across architectures:** does the effect hold for both CNNs and a ViT?

## Benchmark

[T-LESS](http://cmp.felk.cvut.cz/t-less/) (Hodaň et al., WACV 2017), in the
[BOP](https://bop.felk.cvut.cz/) format: 30 texture-less industrial parts (electrical
boxes, plugs, connectors) with CAD models, photographed in 20 real cluttered scenes by a
Primesense Carmine sensor (720 × 540 RGB crops). Every visible instance is annotated.
We chose it because it is industrial, has exact CAD models, ships a widely used
synthetic baseline, and is public, so anyone can reproduce the numbers.

### Real-data split (by scene)

| Split | Scenes | Images | Labelled instances |
|---|---|---|---|
| Real train pool | 2, 3, 5, 8, 12, 15, 16 | 3,528 | 19,538 |
| **Real test** | 1, 4, 6, 7, 9, 10, 11, 13, 14, 17, 18, 19, 20 | **6,552** | **48,942** |

We split by **scene**, not by image. Each scene is one pile of parts photographed from 504
viewpoints, so a random image split would put near-duplicates in train and test and
flatter real-data training. The seven train scenes were chosen because together they
contain all 30 objects. The test scenes are never used for training, model selection or
tuning.

An instance is labelled when its visible mask (`mask_visib`) has at least 100 pixels.
That is the same threshold the Synthesizer run uses (`output.min_visible_pixels: 100`).

### Training arms

| Arm | Training data |
|---|---|
| `real200` | 200 images sampled (seed 0) from the real train pool |
| `realall` | all 3,528 real train-pool images (YOLO only) |
| `ours` | 10,000 Synthesizer images, no external assets |
| `ours+real200` | `ours` + `real200` |
| `ourstex` | 10,000 Synthesizer images, same spec plus CC0 surface textures and HDRIs |
| `ourstex+real200` | `ourstex` + `real200` |
| `pbr` | 10,000 images sampled (seed 0) from BOP's 50k BlenderProc `train_pbr` |
| `pbr+real200` | `pbr` + `real200` |

In the mixed arms the 200 real images are repeated 12×, so they make up about 20% of the
samples.

### The Synthesizer data

The spec is written by [`make_spec.py`](make_spec.py). It uses only facts about the
capture setup, nothing from the test annotations:

- The 30 T-LESS CAD models (`models_cad`, millimetres), one labelled class each, 0–1
  instances of each per scene, with `material: random`. This is plain domain
  randomisation: random colours, not the parts' real grey-white plastic.
- Physics: MuJoCo drop onto a table, with convex decomposition (CoACD) for concave parts.
  3–10 primitive distractors per scene.
- One camera with the Primesense focal length (fx 1075.65, fy 1073.90) at 720 × 540,
  principal point at the image centre. It aims at a random part from 0.6–1.0 m, tilted
  up to 75° from vertical. That matches T-LESS's ~0.8 m distance and 15–75° elevations.
- 5 views per physics scene (lighting and environment resampled per view), 64 Cycles
  samples with denoising.
- `ourstex` differs **only** in `workspace.surface.texture_dir` (40 Poly Haven CC0
  textures) and `environment.hdri_dir` (20 Poly Haven CC0 indoor HDRIs, strength
  0.3–1.5). Comparing it with `ours` isolates the value of those assets.

BlenderProc's T-LESS images also use CC0 textures and add real-looking distractor objects
from other datasets, so `ourstex` is the fairer like-for-like comparison and `ours` is
the out-of-the-box result.

## Models

| Model | Type | Initialisation | Budget | Optimiser |
|---|---|---|---|---|
| YOLO11s-seg (Ultralytics) | CNN | COCO-pretrained | 150k samples, batch 16, 640 px | Ultralytics defaults |
| Mask R-CNN, ResNet-50-FPN v2 (torchvision) | CNN | COCO-pretrained detector | 40k samples, batch 4 | SGD, lr 0.005, steps at 75% / 90% |
| Mask R-CNN, DINOv2 ViT-S/14 (timm) + simple feature pyramid | ViT | DINOv2 backbone (LVD-142M), heads from scratch | 40k samples, batch 4 | AdamW, lr 2e-5 backbone / 1e-4 heads, wd 0.05 |

The ViT model follows ViTDet: one stride-14 ViT feature map turned into four levels
(strides 7, 14, 28, 56) by a transposed convolution, identity and two max-pools.

### Fairness rules

- **Same compute per arm:** every arm of a model sees the same number of training samples,
  so a small set is simply repeated more often.
- **Same recipe:** augmentation, schedule and hyper-parameters are identical across the arms
  of a model. Mask R-CNN uses horizontal flip and colour jitter; YOLO uses Ultralytics'
  default augmentation, with mosaic kept on until the end.
- **No test-set selection:** no validation-based early stopping, no best-checkpoint picking.
  The last checkpoint is scored.
- **One evaluator:** all models are scored by [`evaluate.py`](evaluate.py) (pycocotools,
  COCO box and mask AP, at most 100 detections per image), not by each framework's own metric.
- Compare **arms within a model**. The models start from different pretraining, so
  comparing across models says little about the data.

## Results

See **[results.md](results.md)** (generated) and `results.json` (every run's metrics).
COCO AP is averaged over IoU 0.50:0.95; AP50 is at IoU 0.5.

Observations, one seed each:

- **Real data alone saturates early.** With YOLO11s-seg, 200 real images give 14.1 box AP
  and all 3,528 give 15.8: seven scenes show too few arrangements and backgrounds.
- **Synthetic data beats this amount of real data, for all three models.** BlenderProc
  PBR alone vs 200 real: 37.7 vs 14.1 (YOLO), 67.2 vs 30.0 (Mask R-CNN R50), 47.8 vs 23.4
  (Mask R-CNN ViT-S).
- **Mixing helps further.** Adding the 200 real images to BlenderProc gives +10.3, +6.8 and
  +11.6 box AP respectively. Most of the gain is fewer detections on background clutter
  (28% → 8% of confident R50 predictions); confusion between near-identical parts barely
  changes. Details: [learnings.md](learnings.md), [analysis_real_test.md](analysis_real_test.md).
- **Synthesizer data improves the real-data model for all three architectures.** Our
  plain set plus 200 real images gives 37.0 (YOLO), 65.2 (R50) and 46.1 (ViT-S) box AP,
  i.e. +22.9, +35.2 and +22.7 over 200 real images. Alone, it beats 200 real images on
  every model.
- **It does not yet match BlenderProc** (9–13 AP behind when mixed, 20–22 alone). The
  diagnostics place the gap on backgrounds: 54–63% of its confident predictions are on
  background clutter vs 17–28% for BlenderProc, while wrong-class rates are similar. The
  plain spec uses one flat untextured table.
- **Textured tables and HDRI lighting confirm it.** Changing only those, the
  synthetic-only score rises by +21.4 (YOLO), +8.5 (R50) and +10.1 (ViT-S) box AP, and
  YOLO on our textured set alone matches BlenderProc (37.1 vs 37.7). Mixed with 200 real
  images the gain is smaller (+0.8 to +3.3), because real images already teach the
  background.
- **The remaining gap to BlenderProc (8–11 AP when mixed) is in occluded and small
  parts.** BlenderProc scenes hold about twice as many parts per image, so clutter
  density is the next variable we test. See [learnings.md](learnings.md).
- **Generator ablations (validation split, synthetic only, 2 seeds).** Against the
  textured base (41.4 box AP), denser piles give **+3.1** and sensor noise **+2.7**, both
  beyond the seed spread; dimmer lighting (−1.5) and grey-white part colours (−1.4, noisy)
  do not help. Combined, dense + noise gives **+5.2** (46.5 box AP); going denser still
  (11 parts per image) adds nothing. See [ablation.md](ablation.md) and [learnings.md](learnings.md#11-generator-ablations-denser-piles-and-sensor-noise-help-dimmer-light-and-grey-parts-do-not).
- **Tuned spec on the test scenes (one seed; tuned on `real_val`, reported separately).**
  10k images with dense + noise raised YOLO trained on synthetic data alone from 37.1 to
  47.5 box AP, but not Mask R-CNN (R50 +1.2, ViT-S −1.1), because the ablations were
  screened with YOLO only. See [learnings.md](learnings.md#13-test-scene-confirmation-the-tuning-transferred-to-yolo-not-to-mask-r-cnn).
- **Screening with two model families, then 3 seeds on the test scenes.** Every ablation
  was re-scored with Mask R-CNN R50 as well. Only denser piles helped both families, and
  R50 kept gaining up to 0–3 instances per part (`dense3`). Over 3 seeds on the test
  scenes, `dense3` beats the textured set on **every** model: YOLO 46.7 (+8.1), R50 58.7
  (+2.2), ViT-S 37.0 (+1.5) box AP, synthetic data only. YOLO on `dense3` also beats
  BlenderProc (38.3); Mask R-CNN still trails it by 8–10 points. See
  [learnings.md](learnings.md#18-baseline-reached-dense3-gains-on-every-model-family-3-seeds-test-scenes).

## Learning from the results

The study also tells us what to change in the generator. That needs more than one number
per arm, and it needs a way to try changes without tuning on the test scenes.

### Diagnostics

- **[`dataset_stats.py`](dataset_stats.py)** compares training sets with real images
  before any training: labels per image, visible area, occlusion (visible fraction),
  brightness, contrast, saturation, sharpness, sensor noise, and a domain-gap score (KID
  on DINOv2 features, real-vs-real ≈ 0). The real reference is the real train pool, never
  the test scenes. Output: [dataset_stats.md](dataset_stats.md).
- **[`analyze.py`](analyze.py)** explains a trained model's score: AP per object, recall by
  occlusion and by size, and what the confident predictions are (correct, duplicate, wrong
  class, poor localisation, background). Output: `analysis_<split>.md`. Every training run
  saves its predictions, so this needs no re-inference.

| Diagnostic pattern | Likely generator cause | Knob to try |
|---|---|---|
| Many background false positives | backgrounds and distractors unlike real clutter | `environment.hdri_dir`, `surface.texture_dir`, `distractors.asset_dir` |
| Wrong-class errors | parts confused; colour/material cues misleading | `material` (keep, random, or an HSV/roughness range), per-part counts |
| Low recall when heavily occluded | piles sparser than real | `count`, `spawn_area`, `drop_height` |
| Low recall on small objects | camera distance or blur mismatch | `cameras[].distance`, render resolution |
| Sharpness or noise far from real | renderer cleaner or softer than the sensor | `render.sensor_noise` (blur: no knob yet) |
| One object far below the rest | that part's mesh, material or frequency | per-object spec |

### Iteration protocol

1. **Validation split, not test.** Generator variants are scored on `real_val`: the 3,328
   real-train-pool images not in `real_200`, from the 7 train scenes. Only arms trained
   **without** real images are scored there, because real-trained arms share those scenes.
   The 13 test scenes are used only for final, reported runs.
2. **Screen cheaply.** First check `dataset_stats.py` (no training). Then train YOLO11s-seg
   on 3k images of the variant (synthetic only), 2 seeds, and score on `real_val`.
3. **One change at a time,** against the current best spec. Keep it only if it beats the
   seed spread.
4. **Confirm once.** Render 10k with the chosen spec and run the full protocol on the test
   scenes. Report it as a separate "tuned on real_val" row next to the untuned results,
   never in place of them.
5. **Log every finding** in [learnings.md](learnings.md): evidence → change → effect on
   `real_val` → decision. A missing knob becomes a roadmap item.

## Reproduce

Hardware used: NVIDIA RTX PRO 4000 Blackwell (24 GB, driver 595.84), Intel i7-13700,
31 GB RAM. Software: Blender 5.0.1 (`bpy`), MuJoCo 4.1.0, CoACD, PyTorch 2.11.0 + CUDA
12.8, torchvision 0.26.0, Ultralytics 8.4.226, timm 1.0.31, pycocotools.

Two environments keep Blender's `numpy<2` apart from the training stack:

```bash
conda create -n synth python=3.11 && conda activate synth
pip install -e ".[decompose,dev]" bpy           # from the repo root
conda create -n synth-train python=3.11 && conda activate synth-train
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics pycocotools timm opencv-python pillow pyyaml
```

Data (about 34 GB from the BOP Hugging Face mirror, plus about 150 MB of Poly Haven CC0 assets):

```bash
mkdir -p ~/datasets/tless && cd ~/datasets/tless
for f in tless_base tless_models tless_test_primesense_all tless_train_pbr; do
  curl -LO https://huggingface.co/datasets/bop-benchmark/tless/resolve/main/$f.zip; done
unzip tless_base.zip && for f in tless_models tless_test_primesense_all tless_train_pbr; do unzip $f.zip -d tless; done
```

The textured arm needs a folder of surface images and a folder of `.hdr` maps. We used 40
Poly Haven textures (2k diffuse, from the floor, wood, concrete, fabric, plaster, metal,
plastic and man-made categories) and 20 indoor HDRIs (1k), sampled with seed 0 through
the [Poly Haven API](https://api.polyhaven.com). Any CC0 set of similar size should do.

Run, from `experiments/tless` (W is the work folder):

```bash
W=~/exp_tless
# 1. Synthetic sets (synth env). 10k frames each; ~4-5 h each on the GPU above.
python make_spec.py --tless ~/datasets/tless/tless --out $W/tless_ours.yaml --output-dir $W/ours
python make_spec.py --tless ~/datasets/tless/tless --out $W/tless_ours_tex.yaml --output-dir $W/ours_tex \
    --textures ~/datasets/polyhaven/textures --hdris ~/datasets/polyhaven/hdris
# the baseline spec (dense3: + sensor noise, 0-3 instances per part; uses the "@starter" pack)
synth assets fetch
python make_spec.py --tless ~/datasets/tless/tless --baseline --out $W/tless_dense3.yaml --output-dir $W/ours_dense3
(cd $W && synth generate tless_ours.yaml && synth generate tless_ours_tex.yaml && synth generate tless_dense3.yaml)

# 2. COCO sets and YOLO layout (synth-train env)
python build_sets.py --tless ~/datasets/tless/tless --out $W/sets --only real pbr
python build_sets.py --tless ~/datasets/tless/tless --out $W/sets --only ours --ours $W/ours --ours-name ours
python build_sets.py --tless ~/datasets/tless/tless --out $W/sets --only ours --ours $W/ours_tex --ours-name ourstex
python build_sets.py --tless ~/datasets/tless/tless --out $W/sets --only ours --ours $W/ours_dense3 --ours-name dense3
python to_yolo.py --sets $W/sets --out $W/yolo

# 3. Train and score every arm (each writes runs/<model>_<arm>_s<seed>/metrics.json)
A="real200 ours ours+real200 ourstex ourstex+real200 dense3 dense3+real200 pbr pbr+real200"
./run_yolo_arms.sh realall $A
./run_mrcnn_arms.sh r50  $A
./run_mrcnn_arms.sh vits $A
# extra seeds: train_yolo.py / train_maskrcnn.py --arm <arm> --seed 1 (and 2)

# 4. Tables
python collect_results.py --runs $W/runs --out .
```

Change the seed with `--seed` on `train_yolo.py` / `train_maskrcnn.py`. `after_gen.sh`
chains steps 2–3 behind a running `synth generate`.

| File | Purpose |
|---|---|
| `make_spec.py` | T-LESS-matched Synthesizer spec |
| `build_sets.py` | BOP / Synthesizer output → COCO json (RLE masks, obj ids 1–30); real split |
| `to_yolo.py` | COCO → YOLO-seg layout; defines the arms (`ARMS`) |
| `train_yolo.py`, `run_yolo_arms.sh` | YOLO11s-seg training + scoring |
| `train_maskrcnn.py`, `run_mrcnn_arms.sh` | Mask R-CNN (R50 or DINOv2 ViT-S) training + scoring |
| `evaluate.py` | COCO box/mask AP with pycocotools |
| `collect_results.py` | `results.md`, `results.json` |
| `dataset_stats.py` | training data vs real images, before training (`dataset_stats.md`) |
| `analyze.py` | per-object AP, recall by occlusion/size, error mix (`analysis_<split>.md`) |
| `learnings.md` | findings and the generator changes they lead to |

Train scripts take `--eval-set real_val` for generator iteration (default `real_test`),
and `--eval-only` to re-score a finished run from its saved weights.
| `after_gen.sh` | wait for a render, then build sets and train on it |

## Limitations

- **Seeds:** the headline arms (real only, `dense3`, `dense3` + real, BlenderProc with and
  without real) have 3 seeds each, reported as mean ± std. Rows marked n = 1 come from a
  single training run; differences of a few AP points there may be noise.
- **One benchmark, one task:** T-LESS is table-top clutter seen by a structured-light
  sensor, not dense bin picking with a stereo camera, and only detection and instance
  segmentation are measured here, not 6D pose. A result here suggests the method
  transfers; it does not prove it for a specific cell.
- **YOLO polygons:** YOLO-seg labels keep the largest outer contour of each mask, so
  instances split into several visible pieces lose the smaller ones. Mask R-CNN trains on
  the full masks.
- **Matching the benchmark:** the Synthesizer spec was matched to the T-LESS camera and
  parts by hand, as a user would for their own cell. The "tuned" rows then add two
  settings chosen on `real_val` with YOLO (never on the test scenes); every other
  Synthesizer row is untuned.
- **Shared machine:** some runs shared the GPU with other services or with a render. That
  affects the `train min` column, not the metrics.

## Licences and credits

- T-LESS images, annotations, CAD models and the BOP BlenderProc PBR images: **CC BY 4.0**
  ([bop-benchmark/tless](https://huggingface.co/datasets/bop-benchmark/tless)). Please cite
  Hodaň et al., *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*,
  WACV 2017, and the BOP challenge papers.
- Textures and HDRIs: [Poly Haven](https://polyhaven.com), **CC0**.
- Models and libraries: Ultralytics YOLO (**AGPL-3.0**; used only to run this experiment,
  not shipped with Synthesizer), torchvision (BSD-3-Clause), DINOv2 weights via timm
  (Apache-2.0), pycocotools (BSD-2-Clause).
- `samples.jpg` contains downscaled T-LESS and BOP PBR images (CC BY 4.0, credited above).
  Otherwise this folder includes no third-party data; the datasets are downloaded by the commands above.
