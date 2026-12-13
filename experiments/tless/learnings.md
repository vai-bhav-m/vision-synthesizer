# What the T-LESS study teaches us about data synthesis

A running log. Each entry records the evidence, the change it suggests to Synthesizer (a
spec setting or a new feature), what happened when we tried it on `real_val`, and the
decision. Protocol: [README → Learning from the results](README.md#learning-from-the-results).

## Observations so far (before Synthesizer arms are scored)

### 1. Variety beats volume for real data
- **Evidence:** YOLO11s-seg reaches 14.1 box AP with 200 real images and only 15.8 with all
  3,528 (one seed each). The extra images are more viewpoints of the same 7 piles.
- **Implication:** the value of synthetic data here is new arrangements, backgrounds and
  lighting, not more pixels of the same scenes. Synthesizer's per-scene randomisation and
  `views_per_scene` should favour many scenes over many views of each scene.
- **To test:** `randomization.views_per_scene` 1 vs 5 at equal image count.

### 2. The BlenderProc reference looks unlike real images on several axes and still wins
From [dataset_stats.md](dataset_stats.md), median values, real train pool vs BlenderProc PBR:

| | real | BlenderProc |
|---|---|---|
| instances per image | 6 | 15 |
| visible fraction | 0.94 | 0.75 |
| sharpness (Laplacian var.) | 1462 | 262 |
| noise sigma | 1.8 | 1.0 |
| contrast | 74 | 51 |

- BlenderProc trains on **denser, more occluded, less textured and cleaner** images than
  the real ones, and it still beats real data. (Laplacian variance mostly measures
  high-frequency content such as background texture and sensor noise, not focus; see
  observation 7.) Matching real statistics exactly is not required.
  Harder, more varied scenes generalise well.
- **To test:** Synthesizer clutter density (`count`, `spawn_area`) at the real level vs
  the BlenderProc level.
- **Possible new features:** sensor noise and blur (`render.noise`, `render.blur`). There
  is no knob for these today. Worth adding only if the screen shows sharpness or noise
  matter.

### 3. Background false positives are what a little real data fixes; part confusion is not
From [analysis_real_test.md](analysis_real_test.md), Mask R-CNN R50, confident predictions (score ≥ 0.3):

| training data | box AP | recall | correct | wrong class | background |
|---|---|---|---|---|---|
| 200 real | 30.0 | 35% | 23% | 59% | 17% |
| BlenderProc 10k | 67.2 | 74% | 47% | 23% | 28% |
| BlenderProc 10k + 200 real | 74.0 | 83% | 65% | 25% | 8% |

- Adding 200 real images to synthetic data cuts background false positives from 28% to 8%
  of confident predictions and barely moves wrong-class errors. The synthetic-to-real gap
  shows up mainly as **detections on real clutter that never appeared in training**.
- **Generator change suggested:** backgrounds and distractors closer to a real cell
  (textured surfaces, HDRIs, distractor meshes). The `ourstex` arm tests the first two;
  its background share is the number to watch.

### 4. Wrong class is a fine-grained limit: confused parts differ by millimetres
Most confused pairs (true → predicted, R50 on BlenderProc), with CAD sizes:

| pair | confident errors | extents (mm) | mean surface distance after alignment |
|---|---|---|---|
| 1 → 2 | 3,372 | 35×35×61 vs 43×43×62 | 2.0 mm |
| 4 → 24 | 1,215 | 40×40×78 vs 43×43×81 | 3.4 mm |
| 19 → 20 | 898 | 66×76×47 vs 83×76×47 | 3.2 mm |
| 2 → 3 | 824 | 43×43×62 vs 48×48×62 | 1.3 mm |
| 21 ↔ 22, 25 ↔ 26 | ~500 each | near-identical boxes | 1.6, 2.3 mm |

- The model is right about *what kind* of part it sees and wrong about *which size*.
  With no texture, apparent size and small features are the only cues, so the
  camera-distance distribution and image sharpness carry the class signal.
- **Generator changes suggested:** match the camera-distance range to the real one
  (a size cue only works if the scale prior is right); keep renders sharp enough to
  resolve millimetre features. For the user's own parts: near-duplicate variants need
  the same care, and the same table can be produced for them.

### 5. Occluded and small parts are where all models fail
Recall of R50 on BlenderProc + 200 real: 14% for parts less than 30% visible, 65% at
30–60%, 90%+ above that; 12% for parts under 32×32 px. BlenderProc already trains on
denser piles than real (observation 2), so density alone does not close this.

### 6. CNN vs ViT under the same budget
Mask R-CNN with ResNet-50 (COCO-pretrained detector) beats the DINOv2 ViT-S version on
every arm (74.0 vs 59.4 box AP with BlenderProc + 200 real); the ViT makes more
wrong-class errors (35–39% vs 23–25%). Its heads start from scratch, so 40k samples is
short for it. Compare data arms within a model, not models with each other.
Per-object, obj_07 is the outlier: 3.8 mask AP from BlenderProc alone (R50) and 64.1
once 200 real images are added, so its synthetic appearance is the most off.

### 7. Our plain set, before training: flat backgrounds and toy colours
Measured before any model was trained on it, so this is a prediction, checked once
scores arrive. From [dataset_stats.md](dataset_stats.md), medians:

| | real | BlenderProc | ours (plain) |
|---|---|---|---|
| domain gap (KID ×1000, lower = closer) | 0 | 2,521 | 3,467 |
| instances per image | 6 | 15 | 7 [p10 = 1] |
| contrast (grey std) | 74 | 51 | 29 |
| sharpness (Laplacian var.) | 1462 | 262 | 40 |
| noise sigma | 1.8 | 1.0 | 0.5 |
| brightness | 90 | 101 | 124 |

Looking at samples side by side (real on top, ours below) explains every row:
- **Backgrounds:** real scenes have marker boards, wood grain and lab clutter; ours is
  one flat, untextured plane. That is most of the missing contrast and "sharpness".
- **Part colour:** every T-LESS part is grey-white plastic; `material: random` paints
  ours in saturated pastels. Colour is no cue between classes here, but the model never
  sees white parts on a busy background.
- **Sensor:** real images carry noise and slight JPEG/demosaic artefacts; ours are clean.
- **Brightness:** ours are brighter; lighting irradiance could come down.

Predictions to check against scores: the plain set will trail BlenderProc and show a
**higher background-FP share** (observation 3). The textured arm (`ourstex`: Poly Haven
surfaces and HDRIs) should close part of the gap.
**Generator changes queued:** (1) a material range that can say "grey-white plastic
with varied roughness" rather than keep-or-random; (2) `render.noise` for sensor
noise; (3) lower default irradiance. Each tested on `real_val` one at a time.

### 8. Plain set scored: helps a lot, trails BlenderProc, and the gap is background
Box AP, one seed:

| | YOLO11s-seg | Mask R-CNN R50 | Mask R-CNN ViT-S |
|---|---|---|---|
| 200 real | 14.1 | 30.0 | 23.4 |
| ours plain | 15.7 | 47.7 | 26.0 |
| ours plain + 200 real | 37.0 | 65.2 | 46.1 |
| BlenderProc + 200 real | 48.0 | 74.0 | 59.4 |

- **Our data improves the real-data model for all three architectures:** +22.9, +35.2 and
  +22.7 box AP over 200 real images alone. Alone, it beats 200 real images everywhere
  (barely for YOLO and the ViT).
- **It trails BlenderProc** by 9–13 AP when mixed with real, 20–22 AP alone.
- **The prediction from observation 7 holds.** Share of confident predictions on
  background, synthetic only: ours 54% (R50), 63% (ViT), 60% (YOLO) vs BlenderProc 28%,
  17%, and real-only 17% (R50). Wrong-class shares are similar to BlenderProc's
  (19–27% vs 23–39%), so part shapes are rendered usefully. **The models learned the
  parts but not what a real background looks like.**
- Real data fixes most of it (background drops to 8–13%), which is why the mixed arm
  closes most of the gap.
- Recall on occluded (< 30% visible) and small parts stays the weakest, as for every arm.
- **Next:** the textured arm (`ourstex`) is the direct test of the background
  hypothesis. If its background share falls toward BlenderProc's, backgrounds are the
  first thing to fix in the default spec.

### 9. Textured set, before training: closer to real, and too bright
The textured set uses the same layouts, parts and cameras as the plain one (label
statistics are identical), so it changes one thing: Poly Haven table textures and
HDRI environments. Medians from [dataset_stats.md](dataset_stats.md):

| | real | BlenderProc | plain | textured |
|---|---|---|---|---|
| domain gap (KID ×1000) | 0 | 2,521 | 3,467 | 2,829 |
| sharpness (texture content) | 1462 | 262 | 40 | 134 |
| noise sigma | 1.8 | 1.0 | 0.5 | 1.1 |
| brightness | 90 | 101 | 124 | 142 |
| contrast | 74 | 51 | 29 | 33 |

- Textures close about two thirds of the domain-gap difference to BlenderProc.
- HDRI lighting at strength 0.3–1.5 on top of the lamps makes images **brighter still**
  (142 vs 90 real); contrast barely moves. Lower lighting is now a stronger candidate.
- Prediction: textured scores between plain and BlenderProc, with a lower background
  share than plain.

### 10. Textures and HDRIs: the background hypothesis holds
Box AP, one seed. The textured set differs from plain only in table textures and HDRI
lighting (same layouts, parts, cameras):

| | YOLO11s-seg | Mask R-CNN R50 | Mask R-CNN ViT-S |
|---|---|---|---|
| plain | 15.7 | 47.7 | 26.0 |
| **textured** | **37.1** | **56.2** | **36.1** |
| BlenderProc | 37.7 | 67.2 | 47.8 |
| plain + 200 real | 37.0 | 65.2 | 46.1 |
| **textured + 200 real** | **40.3** | **66.0** | **48.6** |
| BlenderProc + 200 real | 48.0 | 74.0 | 59.4 |

- **Synthetic only, textures add +21.4, +8.5 and +10.1 box AP.** YOLO trained on our
  textured set alone now matches BlenderProc (37.1 vs 37.7).
- Background share of confident predictions fell as predicted: 60 → 45% (YOLO),
  54 → 47% (R50), 63 → 42% (ViT). That is still above BlenderProc (17–28%).
- **Mixed with real, textures add only +0.8 to +3.3.** The 200 real images already
  taught the background, so the remaining 8–11 AP gap to BlenderProc + real is elsewhere.
- **Where that remaining gap is** (R50, mixed): recall for parts < 30% visible 9% vs 14%
  for BlenderProc; small parts 7% vs 12%; wrong class 31% vs 25%. BlenderProc scenes hold
  15 parts per image against our 7 (observation 2), so they show the model far more
  occlusion. **Clutter density is the next variable to test.**
- **Decision:** textured surfaces and HDRIs should be the default for detection data. The
  spec already supports them (`workspace.surface.texture_dir`, `environment.hdri_dir`);
  the gap is that a new user has to find and download a texture library first.

### 11. Generator ablations: denser piles and sensor noise help; dimmer light and grey parts do not
YOLO11s-seg, 3,000 synthetic images each, no real images in training, scored on `real_val`
(3,328 real images from the train scenes; the test scenes untouched). Two seeds; ± is half
the spread between seeds. The base is the first 3,000 images of the textured set; each
variant changes exactly one thing. Generated table: [ablation.md](ablation.md).

| variant | change | instances / image | box AP | Δ vs base | mask AP |
|---|---|---|---|---|---|
| base | textured spec | 6.8 | 41.4 ± 0.7 | – | 36.5 |
| **dense** | every part count `[0, 1]` → `[0, 2]` | 9.5 | **44.4 ± 0.0** | **+3.1** | 39.6 |
| dim | irradiance and HDRI strength about halved | 6.8 | 39.8 ± 0.5 | −1.5 | 35.2 |
| grey | grey-white plastic range instead of random colours | 6.8 | 39.9 ± 2.0 | −1.4 | 35.6 |
| **noise** | `render.sensor_noise: [1, 3]` | 6.8 | **44.0 ± 0.6** | **+2.7** | 39.1 |

- **Denser piles: +3.1, both seeds above both base seeds** (44.4 / 44.5 vs 42.1 / 40.7).
  Large-object AP rises most (58.5 → 63.6), consistent with more partial occlusion during
  training. Instances per image went from 6.8 to 9.5, still below BlenderProc's ~15, so
  denser still is worth trying.
- **Sensor noise: +2.7, both seeds above both base seeds** (44.6 / 43.4). It costs nothing
  at render time and closes the noise gap from observation 7 (renders 0.5 vs real 1.8).
- **Dimmer lighting: −1.5.** Matching mean brightness did not help; both seeds sit at or
  below the weaker base seed. Bright, varied lighting is not the problem it looked like in
  observation 9.
- **Grey-white parts: −1.4 with a 4-point seed spread** (37.9 / 41.9): no evidence either
  way. Random colours stay the default; they may act as useful augmentation.
- **Decision:** recommend `sensor_noise: [1, 3]` and higher part counts in the templates and
  guide. Not yet confirmed on the test scenes (protocol step 4).

### 12. Dense + noise add up; denser still does not help
Same protocol as observation 11 (3k synthetic, YOLO11s-seg, 2 seeds, `real_val`).
`densenoise` uses the same layouts as `dense`, so its gain over `dense` is the noise alone.

| variant | instances / image | box AP | Δ vs base | mask AP |
|---|---|---|---|---|
| base | 6.8 | 41.4 ± 0.7 | – | 36.5 |
| dense | 9.5 | 44.4 ± 0.0 | +3.1 | 39.6 |
| noise | 6.8 | 44.0 ± 0.6 | +2.7 | 39.1 |
| **dense + noise** (count `[0, 2]`) | 9.5 | **46.5 ± 0.3** | **+5.2** | **42.3** |
| dense3 + noise (count `[0, 3]`) | 11.3 | 46.4 ± 0.5 | +5.1 | 41.6 |

- **The two gains nearly add up:** +5.2 combined vs +3.1 and +2.7 alone. Noise still adds
  +2.1 on top of the identical dense layouts, so they fix different things.
- **More parts than `[0, 2]` gives nothing more** (46.4 vs 46.5; 11.3 vs 9.5 instances per
  image). Density beyond this needs another route (e.g. a smaller spawn area or more views of
  crowded piles) and is not a priority.
- **Decision:** the tuned spec is the textured spec + part count `[0, 2]` +
  `sensor_noise: [1, 3]`. Next is the one-time confirmation on the test scenes.

### 13. Test-scene confirmation: the tuning transferred to YOLO, not to Mask R-CNN
10k images of the tuned spec (textured + part count `[0, 2]` + `sensor_noise: [1, 3]`),
full protocol on the 13 test scenes, one seed. Box AP; Δ is against the untuned textured
set, which differs only in those two settings.

| | YOLO11s-seg | Mask R-CNN R50 | Mask R-CNN ViT-S |
|---|---|---|---|
| textured | 37.1 | 56.2 | 36.1 |
| **tuned** | **47.5 (+10.4)** | 57.4 (+1.2) | 35.0 (−1.1) |
| BlenderProc | 37.7 | 67.2 | 47.8 |
| textured + 200 real | 40.3 | 66.0 | 48.6 |
| **tuned + 200 real** | 42.3 (+2.0) | 66.3 (+0.3) | 51.2 (+2.6) |
| BlenderProc + 200 real | 48.0 | 74.0 | 59.4 |

- **YOLO, synthetic only: +10.4, and now 9.8 above BlenderProc** (47.5 vs 37.7). Recall
  rises from 35 to 46%. The validation gain (+5.2 at 3k images) more than held up.
- **Mask R-CNN barely moves** (+1.2 and −1.1 alone; +0.3 and +2.6 mixed). The tuning was
  screened with YOLO only, and what YOLO needed (denser piles, noise) is not what limits
  Mask R-CNN. For R50 the hoped-for effect of denser piles is absent: recall on parts
  < 30% visible is 4.2% vs 5.3% before, and BlenderProc's 7.8%. Background predictions
  are unchanged (45% vs 47%).
- **YOLO tuned + 200 real (42.3) scores below tuned alone (47.5).** Every other model and
  set gains from real images, so this needs repeat seeds before reading anything into it.
- **Lesson for the iteration protocol:** screen generator changes with more than one model
  family. A change chosen with one detector can be specific to it. ViT-S and R50 are now
  the better guide to what is still missing, and their gap to BlenderProc (8–13 AP) is
  about occlusion and background, as in observation 10.
- **Decision:** keep dense + noise as the recommended settings (large gain for YOLO, no
  harm elsewhere when mixed with real images), report the tuned rows separately from the
  untuned results, and add a Mask R-CNN R50 screen to the ablation protocol.

### 14. R50 screen: density helps both families, noise helps mostly YOLO
Same 3,000-image variants as observations 11 and 12, now also scored with Mask R-CNN R50
on `real_val` (box AP; table below is seed 0; two-seed means are in observation 15):

| variant | YOLO Δ | R50 Δ |
|---|---|---|
| dense | +3.1 | +1.3 |
| noise | +2.7 | −0.1 |
| dense + noise | +5.2 | +2.2 |
| dense [0,3] + noise | +5.1 | +3.2 |
| dim | −1.5 | −1.0 |
| grey | −1.4 | −0.4 |

R50 base is 55.2; 3,000 BlenderProc images score 60.4, so R50's val gap is 5.2 points.
- **Denser piles are the one change that helps both families**, and R50 keeps gaining
  from denser still ([0,3] per class), where YOLO had levelled off. This fits observation 5
  (occlusion is where every model fails) and BlenderProc's 15 instances per image.
- **Sensor noise is a YOLO-specific gain.** Keep it as an option, but it is not what makes
  the data better for every model.
- Dim light and grey parts hurt both: consistent, so drop them.
- The R50 val gain for dense + noise (+2.2) matches its test gain (+1.2) in sign, so the
  val screen does predict test for R50.

### 15. Seeds settle it: the tuned gain on YOLO is real; density is the cross-model win
**Test scenes, YOLO, 3 seeds** (mean ± std, box AP): tuned **45.5 ± 1.8**, textured 38.6 ± 1.6,
BlenderProc 38.3 ± 1.4. With 200 real: tuned 42.8 ± 1.3, textured 39.2 ± 1.5 (2 seeds),
BlenderProc 49.0 ± 2.6.
- The tuned spec's YOLO gain (+6.9) is several times the seed spread: not luck.
- **Seed spread on one YOLO run is ~2–3 points.** Single-seed differences smaller than
  that (much of observations 8–13 for YOLO) are not evidence on their own.
- Adding 200 real images *lowers* YOLO on the tuned set in all three seeds (−2.7), and
  barely helps it on the textured set, while it adds +10.7 to BlenderProc. The real
  images (repeated 12x, ~20% of samples) seem to give YOLO what our sets already give
  it, the real backgrounds and noise, and cost it synthetic variety. BlenderProc's clean
  rooms lack exactly that. Mask R-CNN still gains 9–16 points from real on every set.

**`real_val`, two seeds per model:**

| variant | YOLO Δ | R50 Δ |
|---|---|---|
| dense | +3.1 | +2.2 |
| noise | +2.7 | +0.6 |
| dense + noise | +5.2 | +3.6 |
| dense [0,3] + noise | +5.1 | **+4.2** |
| one view per scene (on dense + noise) | +5.8 | +2.9 |
| dim | −1.5 | +0.4 |
| grey | −1.4 | +2.0 |
| BlenderProc 3k (reference) | −4.9 | +8.0 |

- With two R50 seeds (± up to 1.9), **density is the one change that clearly helps both
  families**, and denser still ([0,3] per class) is best for R50 at no cost to YOLO.
- Noise: +0.6 for R50 is within its spread. It costs nothing, so it stays on, but it is
  not a cross-model gain.
- Grey parts: −1.4 YOLO, +2.0 R50 (± 1.5): a model-specific trade, not a data gain.
- One view per scene (5x more distinct piles, same image count) helps YOLO a little and
  R50 slightly less than five views; no clear gain.
- **BlenderProc's ranking flips between families**: the worst set for YOLO, by far the best
  for R50. Whatever BlenderProc has that R50 likes (8 points on our base), YOLO does not
  need, so copying BlenderProc wholesale is not the goal either.

### 16. Round 4: re-texturing every view hurts; distractors help R50; grey stays model-specific
Each change is on top of dense + noise (YOLO 46.5, R50 58.0 on `real_val`; 2 seeds per model):

| variant | YOLO Δ | R50 Δ |
|---|---|---|
| `greydn`: grey parts | +2.8 | −2.2 |
| `nodist`: no distractor shapes | −0.3 | −1.4 |
| `pvall`: new table texture and part colours every view | −2.2 | −2.4 |
| `views1`: one view per scene | +0.7 | −0.8 |

- **Per-view re-texturing hurts both families.** Seeing the same pile under new lighting
  is useful, but changing its surfaces each view seems to dilute it. Keep `per_view`
  to lighting and environment (the default).
- **Distractor shapes earn their place**, mostly for R50 (−1.4 without them). Next test: many
  more of them (`moredist`, 10–25 instead of 3–10).
- Grey parts flip sign between families again (observation 15), so they remain
  model-specific. Next test: a 50/50 mix of grey and random-colour parts, which may give
  both families what they each like.
- No round-4 variant beats `dense [0,3] + noise` on both families, so that is the candidate
  spec (`dense3`) confirmed next on the test scenes with all three models and 3 seeds.

### 17. A grey/colour material mix looked like a gain for both families (not confirmed, see 18); more distractors do not
On top of dense + noise (YOLO 46.5, R50 58.0 on `real_val`; 2 seeds per model):

| variant | YOLO Δ | R50 Δ |
|---|---|---|
| `mixgrey`: half the images with grey parts, half with random colours | **+3.0** | **+1.6** |
| `moredist`: 10–25 distractor shapes instead of 3–10 | +0.3 | −2.1 |

- All-grey parts were a trade (YOLO +2.8, R50 −2.2, observation 16). **Mixing** grey and
  colourful parts keeps most of YOLO's gain and turns R50's loss into a gain. Variety of
  material across the set, not the "right" material, is what generalises.
- `mixgrey` was built from two existing renders, so it mixes per image. The generator now
  has a matching option, `material: [random, {grey ranges}]` (one option picked per
  instance), and `mixinst` re-screens it that way before it goes in the candidate spec.
- A few distractors help R50 (observation 16); many more hurt it. Clutter has a sweet
  spot, and the default 3–10 is near it.

**Mask R-CNN seeds, test scenes, synthetic only** (box AP over 3 seeds):
R50: tuned 58.0, textured 56.5, BlenderProc 66.3; ViT-S: tuned 34.7, textured 35.5,
BlenderProc 47.4. Seed spread is about ±1 for Mask R-CNN, smaller than YOLO's. The tuned spec's +1.5 on R50 is
consistent across seeds; on ViT-S it does nothing. BlenderProc's 9–13 point lead on
Mask R-CNN is solid.

### 18. Baseline reached: `dense3` gains on every model family (3 seeds, test scenes)
`dense3` = the textured spec + sensor noise + denser piles (0–3 instances per part).
Box AP on the 13 test scenes, synthetic data only, mean of 3 seeds:

| | YOLO | R50 | ViT-S |
|---|---|---|---|
| textured (untuned) | 38.6 | 56.5 | 35.5 |
| tuned (dense [0,2] + noise) | 45.5 | 58.0 | 34.7 |
| **dense3** | **46.7** | **58.7** | **37.0** |
| Δ dense3 vs textured | **+8.1** | **+2.2** | **+1.5** |
| BlenderProc | 38.3 | 66.3 | 47.4 |

Seeds: YOLO 46.3 / 48.4 / 45.4, R50 59.0 / 59.0 / 58.0, ViT-S 38.4 / 36.5 / 36.1.
With 200 real images (1 seed): YOLO 43.0, R50 67.6, ViT-S 50.3, against 39.2, 66.0,
48.6 for textured + real.
- **This meets the bar:** every family gains, in every seed for R50 and in the mean
  for the other two. The gain is mostly data, not one model's quirk. It is largest for
  YOLO and modest for Mask R-CNN.
- Denser piles ([0,3] instead of [0,2]) are what turned ViT-S from −0.8 to +1.5, as the
  R50 screen predicted (observation 15). The R50 screen is the better predictor for
  Mask R-CNN; YOLO alone would have stopped at [0,2].
- **The material mix did not survive re-screening.** Per instance (`mixinst`, the new
  `material: [random, {grey}]` option): YOLO +1.7, R50 **−2.3**. Per image (`mixgrey`): +3.0 /
  +1.6, but R50's two seeds were 58.3 and 60.8. Material choice is not a reliable
  cross-model gain on T-LESS, so the candidate `dense3mix` (rendered) is not trained.
  The list option stays as a general feature, without a recommendation.
- **The open problem is Mask R-CNN vs BlenderProc**: 8 points (R50) and 10 (ViT-S) behind
  on synthetic data alone. Density closed some of it; screened clutter, lighting,
  material and view changes did not. What remains differs between our scenes and
  BlenderProc's in ways not yet tested: its room of textured walls around the parts,
  real-object distractors, and its part poses (many lie in unstable, tilted poses).

### 19. With vs without Synthesizer data, 3 seeds; generation time on an idle machine
Box AP on the 13 test scenes, mean ± std of 3 seeds for every cell:

| | YOLO | R50 | ViT-S |
|---|---|---|---|
| 200 real only | 15.2 ± 1.0 | 31.0 ± 0.9 | 23.5 ± 1.3 |
| dense3 only | 46.7 ± 1.5 | 58.7 ± 0.6 | 37.0 ± 1.2 |
| dense3 + 200 real | 43.8 ± 1.2 | 67.3 ± 0.3 | 50.5 ± 0.7 |
| BlenderProc only | 38.3 ± 1.4 | 66.3 ± 0.8 | 47.4 ± 1.3 |
| BlenderProc + 200 real | 49.0 ± 2.6 | 73.6 ± 0.5 | 58.9 ± 0.6 |

- **The product bar holds over seeds.** Synthesizer data alone beats 200 real images by
  +31.5 / +27.7 / +13.5; added to them it gives +28.6 / +36.3 / +27.0. Every gap is more
  than ten times the seed spread. The one-seed numbers moved by at most 1.1 AP.
- **YOLO still prefers synthetic data alone** (43.8 with real vs 46.7 without), on every
  seed. Both Mask R-CNN models gain 9–14 points from the same 200 real images. The ~20%
  real mix suits Mask R-CNN's schedule, not YOLO's; BlenderProc + real does gain with
  YOLO, so the mix ratio, not the real images, is the likely cause.
- **Gap to BlenderProc with real images**: 6.3 (R50) and 8.4 (ViT-S), slightly smaller
  than on synthetic data alone (7.6, 10.4).
- **Generation time (idle machine, `tless_dense3` spec, RTX PRO 4000 Blackwell + i7-13700):**
  preparing the 30 T-LESS meshes (convex decomposition, once per dataset) took 21 min
  on the CPU. After that, 200 images (40 physics scenes × 5 views) took 244 s on the GPU,
  **1.2 s per image** all in (render alone 0.97 s), and 20 images took 144 s with
  `device: cpu`, **7.2 s per image** (render 6.9 s). So 10k images is about 3.7 h on the
  GPU and about 20 h on the CPU alone. The 10k set used in the study took 5.5 h because
  the GPU was training models at the same time.

### 20. How much data is needed (3 seeds, test scenes)
Box AP, mean of 3 seeds; `dense3` spec throughout:

| | YOLO | R50 | ViT-S |
|---|---|---|---|
| 50 real | 13.1 | 25.6 | 15.2 |
| 200 real | 15.2 | 31.0 | 23.5 |
| 1k Synthesizer | 30.8 | 46.2 | 25.6 |
| 3k Synthesizer | 38.5 | 54.8 | 33.1 |
| 10k Synthesizer | 46.7 | 58.7 | 37.0 |
| 10k Synthesizer + 50 real | 40.8 | 66.5 | 46.9 |
| 10k Synthesizer + 200 real | 43.8 | 67.3 | 50.5 |

- **1k synthetic images already beat 200 real ones** on every model: +15.6 (YOLO), +15.2
  (R50), +2.1 (ViT-S, close to the seed spread). 1k images take about 20 minutes to render.
- **Not saturated at 10k.** 3k → 10k still adds 8.2 / 3.9 / 3.9 points, so larger sets are
  likely to help further, most of all for YOLO.
- **A few real images go a long way with Mask R-CNN.** 50 real images on top of 10k
  synthetic give 90% (R50) and 74% (ViT-S) of the gain that 200 real images give.
- **YOLO again drops when real images are mixed in** (40.8 with 50 real, 43.8 with 200, 46.7
  without). With 50 real images each one is repeated 48 times to reach ~20% of samples,
  and the drop is bigger, which supports the mixing ratio as the cause (observation 19).
  A lower real share for YOLO is worth a test.

## Next experiments

**Goal (when to stop iterating):** a generator change ships as a recommended default only
if it gains on *every* model family, YOLO11s-seg and Mask R-CNN R50 on `real_val`, then
YOLO, R50 and ViT-S on the test scenes over several seeds. A gain on one family alone can
be a model quirk; a gain across all of them is a property of the data.

**Product bar (user, 2026-12-11):** the product does not have to beat BlenderProc. It has
to improve every model consistently over training without our synthetic data, so the
comparison that decides shipping is *with* vs *without* Synthesizer data, not Synthesizer vs
BlenderProc. BlenderProc stays in the tables as a reference point only.

**Status:** a shippable baseline exists (`dense3`, observation 18). The Mask R-CNN gap to
BlenderProc (8-10 AP) is parked as later work, not a blocker. Against the product bar,
`dense3` wins by a wide margin on every model (box AP, test scenes, 3 seeds each,
observation 19):

| model | 200 real only | dense3 only | dense3 + 200 real |
|---|---|---|---|
| YOLO11s-seg | 15.2 | 46.7 | 43.8 |
| Mask R-CNN R50 | 31.0 | 58.7 | 67.3 |
| Mask R-CNN ViT-S | 23.5 | 37.0 | 50.5 |

How much data is needed: observation 20. Next for YOLO: a lower real-image share
(for example 5% instead of 20%) to see whether real images then add on top of synthetic.

Later candidates: distractor meshes instead of primitives, objects inside a textured box
(BlenderProc's room), real-photo table textures.
