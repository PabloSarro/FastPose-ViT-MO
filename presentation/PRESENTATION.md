# Semester project presentation: brief, script and figures (15 min + Q&A)

_Version of 2026-12-08 (presentation on 2026-12-15). Speaker: Pablo Sarró Sánchez, EPFL CVLab. Supervisor: Prof. Mathieu Salzmann. Co-supervisor: Pierre Ancey._

This document is **self-contained**. It is written so that an assistant **without access to the code repository** can build the full slide deck from this file and the PNG files in `figures/` (33 files, uploaded together with it). Everything needed is here: context, glossary, slide-by-slide content, speaker notes, the likely questions with their answers, a figure catalogue and the raw numbers behind every chart.

## Contents

- Part A: Instructions for the slide-making assistant
- Part B: Project context and glossary
- Part C: Timing
- Part D: The slides (main talk)
- Part E: Backup slides
- Part F: Figure catalogue
- Part G: Chart data (to rebuild any chart natively)
- Part H: Maintenance: the provisional number and how to update (for Pablo, in the repository)

---

# Part A: Instructions for the slide-making assistant

1. **Tool and style.** The deck is built in **Google Slides**. Follow the **visual style of the sample presentation** Pablo provides: fonts, colours, title placement and logos. The PNG figures are deliberately neutral: white background, greys, and one blue accent (`#1f5fbf`) marking the adopted option or our method. They fit any template. If the template's accent colour differs, either keep the PNGs or rebuild the chart natively from Part G.
2. **One idea per slide.** Each main slide in Part D has a **title** (use it, or shorten it), an **"On the slide"** block (table + figures), **"Say"** (speaker notes: put them in the slide's speaker-notes field, not on the slide) and **"If asked"** (Q&A preparation: put it in the speaker notes after the "Say" bullets, under a line `Q&A:`).
3. **Tables.** Make every table a **native Google Slides table**, not an image. Highlight the adopted row (bold, or the template's accent colour). Keep the numbers **exactly** as written: three decimals, a leading dot (`.732`), "val / test" order. Never round differently, never invent or "improve" a number. If a cell is too long, shorten the **label**, never the number.
4. **Figures.** Each slide names its figure files (`figures/....png`). Insert them as images. If you cannot insert images (for example, through an API without upload), put a grey placeholder box with the exact file name and the caption from Part F, so Pablo can drop them in.
5. **One provisional number.** Every number is final except one: YCB-V, PBR only, **.737**\* (slides 14 and 15, and the hatched bar of `chart_final_results.png`). Its training is still running. Write it with the asterisk and put the footnote "* provisional: training still running" on each slide that shows it. Pablo will replace it.
6. **Density.** Slides are for a 15-minute talk, so keep text on slides minimal: titles + tables + figures + at most 3 short bullets. Everything else goes into the speaker notes.
7. **Order and count.** Keep the order of Part D (16 main slides, numbered 0–15), then a divider "Backup", then the backup slides of Part E. The structure follows the supervisors' advice: introduction from general to specific → problematic → methodology → experiments, results and discussion (one comparison per slide, with the "why") → final pipeline and results → conclusion that answers the problematic.
8. **Language.** English. Use the terms of the glossary (Part B) consistently.

---

# Part B: Project context and glossary

## The project in one paragraph

**FastPose-ViT** (Ancey et al., WACV 2026) is a Vision Transformer that estimates the 6D pose (3D rotation + 3D position) of **one spacecraft** from a crop of one image, by **direct regression**: the network outputs 9 numbers. This semester project turns it into a **multi-object 6D pose estimator** for the **BOP benchmark** (household and industrial objects in cluttered, occluded real scenes), trained **only on synthetic (PBR) images**, and measures it with the official BOP metrics on three datasets (LM-O, YCB-V, T-LESS). On 18 Nov 2026 the supervisor set the goal to **accuracy first**: cost does not matter, so PnP, bigger backbones, refiners and ensembles are allowed. The work is a **comparative study** of about 15 design settings, run on LM-O with 2 seeds each, followed by transfer of the winning recipe to YCB-V and T-LESS. **Result:** LM-O test AR from .668 (adapted original) to **.732** (dense heads + PnP on ViT-L), T-LESS **.843** (same recipe on ViT-B, 1 seed; 2nd of 52 RGB entries on the public leaderboard).

## The problematic (state it on slide 3, answer it on slide 15)

> *Can a network that regresses the pose of a single spacecraft be turned into an accurate multi-object 6D pose estimator for cluttered, occluded real scenes, trained on synthetic images only? And what does it take?*

**Answer (slide 15):** yes. Adapting it is cheap; accuracy needs more than direct regression. Its bottleneck is the **distance along the camera's line of sight**. Dense mask + XYZ heads with PnP, a bigger backbone and a box-preserving training recipe fix most of it.

## The thread through the talk

From one RGB image, the hard part of the pose is **how far away the object is**. A pose shifted 5 % along the line of sight looks almost identical in the image (4 px) but is 5 cm off in 3D (figure `img_metric_depth_ambiguity.png`). In our numbers, almost every change that matters moves the 3D metric (MSSD) much more than the 2D metric (MSPD) (figure `chart_thread_mssd_vs_mspd.png`). It is introduced on slide 2 and comes back on most comparison slides and in the conclusion.

## Glossary

| Term | Meaning |
|---|---|
| **6D pose** | Rotation R (3 degrees of freedom) + translation T (3 DoF) of an object relative to the camera. |
| **BOP** | Benchmark for 6D Object Pose estimation: common datasets, metrics, default detections and a public leaderboard. We compete in "6D localization of seen objects", RGB category. |
| **LM-O** | Linemod-Occluded: 8 objects, real cluttered and heavily occluded test images (1,445 test instances). Training uses the synthetic images of LM. |
| **YCB-V** | YCB-Video: 21 textured household objects (cans, boxes, tools). |
| **T-LESS** | 30 textureless industrial parts, nearly all symmetric. |
| **PBR images** | Physically-based synthetic renders provided by BOP for training. "PBR only" = no real training image. |
| **PBR + real** | Training also on real annotated images: a separate leaderboard category. Always labelled. |
| **RGB-D** | Methods that also use the depth image at test time: a separate leaderboard category. |
| **AR** | Average Recall: the official BOP19 score = mean of AR_VSD, AR_MSSD and AR_MSPD (each a recall over several error thresholds). 0 to 1, higher is better. |
| **VSD** | Visible Surface Discrepancy: compares the visible surfaces (uses depth rendering). |
| **MSSD** | Maximum Symmetry-aware Surface Distance: 3D distance between model points; **sensitive to depth errors**. |
| **MSPD** | Maximum Symmetry-aware Projection Distance: 2D distance in the image; **almost blind to depth errors**. |
| **Default detections** | The 2D boxes BOP provides for everyone (GDRNPP detector), so pose methods are compared on equal boxes. |
| **Crop** | Square image patch around the detected box, resized to the network input (384 or 512 px). Outside the box: black bands. |
| **Direct regression (DR)** | The network outputs the pose numbers directly: 3 translation parameters U + a 6D rotation. |
| **Size-invariant translation (U_z)** | Depth target = box size × distance / (focal length × object diameter). It is about 1 for every camera and object (same idea as PViT-6D's SIZP). |
| **Apparent rotation** | The rotation as seen along the viewing ray of the object (the original FastPose-ViT choice). |
| **Class token** | A learned per-object embedding added to the ViT's [CLS] token, so one shared network knows which object it looks at. |
| **Dense heads** | Two extra outputs from the ViT's patch tokens through a small decoder: a 64×64 **visible mask** and a 64×64 **XYZ map** (for each pixel, the 3D point on the object model it shows, normalised to [−1, 1]). |
| **PnP (+ RANSAC + LM)** | Perspective-n-Point: solves the pose from 2D–3D correspondences (pixels ↔ XYZ points). RANSAC rejects wrong matches; Levenberg–Marquardt refines. |
| **`pnp_init` / regressed R + PnP t** | Two hybrid pose modes: PnP started from the regressed pose; regressed rotation with the translation from the correspondences. |
| **Symmetric loss / symmetric XYZ targets** | For a symmetric object several poses are correct: the loss takes the minimum over them, and the XYZ label follows the same choice. |
| **Budget x2 / x4 / x8** | Training samples per epoch: 84k / 169k / 338k on LM-O (more on YCB-V and T-LESS, which have more objects), always 150 epochs. Screening at x2, finals at x4. |
| **Seed** | Independent repeat of the same training. On LM-O, configurations have 2 seeds (a, b) and results are 2-seed means, unless marked "1 seed". The dense models on YCB-V and T-LESS have **1 seed only, because of time constraints**. |
| **Validation (val)** | Noisy-box score: (AR_MSSD + AR_MSPD)/2 on real LM images with **no occlusion**, ground-truth boxes ± 10 % noise. |
| **Test** | Official BOP19 AR on **LM-O test** (heavily occluded), with the default detections. |
| **Adoption rule** | A change is adopted only if its 2-seed mean beats the reference on **both** validation and test. Differences below about .003 are ties (the two seeds of one configuration differ by up to .004). |
| **ViT-B/16, ViT-L/16, ViT-H/14** | Vision Transformer sizes: Base (86M parameters), Large (304M), Huge (632M); /16 = 16-pixel patches. All SWAG-pretrained. |
| **`domain_gap` augmentation** | The original's photometric augmentation set (colour, tone, blur, noise, sun flare, compression), each applied with probability p. |
| **Refiner** | Render-and-compare network: renders the object at the current pose and predicts a correction (ours: ConvNeXt-B; public: CosyPose). |

## Key numbers to remember

- LM-O test AR: original adapted .668 → **final .732** (+.064), 13th of 55 RGB entries, 3rd among entries labelled PBR-only (best .745).
- T-LESS **.843** (PBR only, ViT-B, 1 seed; 2nd of 52 RGB entries). YCB-V **.830** with real images (ViT-B, 1 seed; 13th of 57); PBR only **.737**\* (ViT-L, 1 seed; * provisional: training still running).
- With real images LM-O reaches **.767** (ViT-L x4, 1 seed), 3rd of 55 RGB entries.
- RGB-D (+ depth correction): LM-O .776, YCB-V .874, T-LESS .868.
- Over 300 training runs across the three datasets (each seed counted); every run is in the report's appendix.

---

# Part C: Timing

| # | Slide | Time | Cumulative |
|---|---|---|---|
| 0 | Title | 0:10 | 0:10 |
| 1 | 6D pose estimation: what and why (general) | 0:40 | 0:50 |
| 2 | BOP: what makes it hard, how it is scored (specific) | 1:00 | 1:50 |
| 3 | Starting point and problematic | 0:50 | 2:40 |
| 4 | Methodology I: FastPose-ViT adapted to multi-object BOP | 1:00 | 3:40 |
| 5 | Methodology II: experimental protocol | 0:40 | 4:20 |
| 6 | C1 Pose output: direct regression vs dense heads + PnP | 1:20 | 5:40 |
| 7 | C2 Loss weights | 1:00 | 6:40 |
| 8 | C3 Symmetric objects | 0:55 | 7:35 |
| 9 | C4 Pixel augmentation and occlusion | 1:00 | 8:35 |
| 10 | C5 Crop framing and box jitter | 0:55 | 9:30 |
| 11 | C6 Scaling: backbone, resolution, budget | 0:55 | 10:25 |
| 12 | C7 Test-time add-ons: ensembles, refiners, detector | 0:45 | 11:10 |
| 13 | Final pipeline | 0:35 | 11:45 |
| 14 | Final results on LM-O, YCB-V, T-LESS | 1:10 | 12:55 |
| 15 | Conclusion: answer to the problematic | 0:55 | 13:50 |
| — | Buffer for interruptions | ~1:10 | 15:00 |
| B1–B11 | Backup slides (questions only) | — | — |

---

# Part D: The slides

Conventions: numbers are LM-O, 2-seed means, **val / test**, unless the slide says otherwise. ⭐ = adopted. In "If asked", **Evidence** = measured, **Hypothesis** = our explanation, not tested. The speaker should say which one it is.

## Slide 0: Title (0:10)

**On the slide:** "From one spacecraft to many objects: multi-object 6D pose estimation with FastPose-ViT on BOP". Pablo Sarró Sánchez · Supervisor: Prof. Mathieu Salzmann · Co-supervisor: Pierre Ancey · CVLab, EPFL · 15 December 2026.
Figure: `img_pose_example_lmo.png` (right half or background): one LM-O photo with ground-truth (green) and predicted (pink dashed) 3D boxes of 8 objects.

**Say:**
- "I turned a pose network built for one spacecraft into one that finds the 3D pose of many everyday objects in cluttered scenes."

## Slide 1: 6D pose estimation, what and why (0:40)

**On the slide:** title "6D pose: where is the object, and how is it rotated?". Three small pictures with captions: a robot grasping (use an icon or stock image from the template), augmented reality (icon), spacecraft docking (`img_speed_spacecraft.png`). One line: "6D pose = rotation R (3 DoF) + translation T (3 DoF) of a known object, relative to the camera, from **one colour image**."

**Say:**
- Robots that grasp, AR that anchors content and spacecraft that dock all need the full rotation and position of a known object.
- We want it from one colour image: cheap and available everywhere. Depth sensors aren't always available (space, outdoors).
- We know the object's 3D model; the task is to find its 6 numbers in the photo.

**If asked:**
- *Why not use depth?* It isn't always available, and RGB-only is its own BOP category. An RGB-D variant is reported on slide 14 and backup B7.

## Slide 2: BOP, what makes it hard and how it is scored (1:00)

**On the slide:** title "BOP: three datasets, four difficulties, one metric".
- Figure `img_datasets.png`: LM-O, YCB-V and T-LESS test images with captions (8 objects, heavy occlusion · 21 textured household objects · 30 textureless parts, mostly symmetric).
- Figure `img_pbr_vs_real.png` (smaller): "train on synthetic renders, test on real photos".
- Three bullets: **occlusion · symmetry · no texture · synthetic → real gap**.
- Metric box: **AR = mean of three recalls: VSD, MSSD (3D, sees depth), MSPD (2D, what the eye sees)**.
- Optional (recommended): figure `img_metric_depth_ambiguity.png`. Left, a driller pose and the same pose 5 % farther away are only 4 px apart in the image; right, seen from above they are 51 mm apart. This is the thread of the talk.

**Say:**
- BOP is the standard benchmark: the same data, metrics and detector boxes for everyone, and a public leaderboard.
- Four difficulties: occlusion, symmetric objects, textureless objects, and the synthetic-to-real gap. We train only on rendered images and test on real photos.
- AR averages three errors; all three treat symmetric poses as correct.
- **Plant the thread:** "Look at this driller: moved 5 cm away from the camera, it moves only 4 pixels in the image. From one colour image, distance is the hard part. MSPD barely sees it, MSSD does. Keep this in mind; it will explain most of what follows."

**If asked:**
- *Why these three datasets?* Three of the seven core BOP datasets, covering occlusion (LM-O), texture and real-image effects (YCB-V), and symmetry without texture (T-LESS). The supervisor named these three.
- *Which leaderboard category?* "6D localization of seen objects", RGB, with the BOP default detections. PBR-only and PBR + real are reported separately and always labelled.

## Slide 3: Starting point and problematic (0:50)

**On the slide:** title "From one spacecraft to cluttered scenes".
- Left: `img_speed_spacecraft.png`, captioned "FastPose-ViT (Ancey et al., WACV 2026): ViT-B/16 regresses 9 numbers, one object, one camera, real-time. SPEED score 0.0093."
- Right: `img_pose_example_lmo.png` (or the LM-O image of `img_datasets.png`): "BOP: many objects, changing cameras, occlusion, symmetry, train on renders only."
- Centre, large, the **problematic**:
  > *Can a network that regresses the pose of a single spacecraft be turned into an accurate multi-object 6D pose estimator for cluttered, occluded real scenes, trained on synthetic images only? And what does it take?*

**Say:**
- FastPose-ViT works very well for one object, one camera and no clutter. BOP breaks all of these.
- Goal set with Mathieu on 18 Nov: **accuracy first**. Cost and model size don't matter.
- Plan: adapt it, then a comparative study of what helps and why, then the final recipe and where it ranks.

**If asked:**
- *Why accuracy first rather than real time?* A "cheap and fast" positioning was judged not attractive enough. The real-time numbers exist (backup B9).

## Slide 4: Methodology I, FastPose-ViT adapted to multi-object BOP (1:00)

**On the slide:** title "Baseline: one network for all objects".
Figure `img_baseline_diagram.png`: RGB image → detector → N crops in one batch → one ViT with a per-object class token → linear head (U, R′) → N 6D poses.
Native table:

| Change from the original | Why it is needed | Effect (LM-O test AR) |
|---|---|---|
| Crops from the BOP default detector | Real boxes at test time | First comparable AR .668 (ground-truth boxes .689) |
| **Size-invariant depth target** U_z = t_z·s / (f·D) | Camera and object size change across BOP | The original depth target: −.038 |
| **Object class token** (one shared network) | The network must know which object it sees | +.005 over per-object heads; one network per object is no better (backup B1) |
| **Symmetric rotation loss** | Symmetric objects have several correct poses | Kept; no measurable effect on LM-O (slide 8) |
| No in-plane rotation augmentation | The principal point isn't at the image centre | Correctness |

Bottom line: **Baseline = direct regression, ViT-B/384, x4: .886 / .668.**

**Say:**
- One network for all objects: the detector gives a box and a label; the label becomes a learned class token that enters every transformer layer.
- The key formula change is depth: predict the ratio between the box size and the size the object would have, which is about 1 for every camera and object.
- Kept from the original: the apparent rotation and SWAG pretraining. Removing them costs .108 and .138 AR (backup B2).
- "This is our baseline: .668 on LM-O. The comparative study starts here."

**If asked:**
- *Is the size-invariant depth new?* No: PViT-6D (SIZP) published the same idea. I found it independently and we credit them. Our contribution is the ablation on BOP and the study.
- *Why a class token rather than one head per object?* The token changes every layer at 768 parameters per object. **Evidence:** +.005 test (2 seeds, x2 and x4). One network per object: LM-O .879 / .669 against .883 / .666 (no better); T-LESS .736 against .762 test (clearly worse). **Hypothesis:** separate networks can't share features between similar objects (T-LESS) and each gets 8–30× fewer optimisation steps.

## Slide 5: Methodology II, experimental protocol (0:40)

**On the slide:** title "How a change is judged". Figure `img_val_vs_test.png`: top row, validation crops (LM, not occluded); bottom row, test crops (LM-O, occluded). Native table:

| | Validation | Test |
|---|---|---|
| Images | Real LM, objects **not occluded** | Real LM-O, **heavily occluded** |
| Boxes | Ground truth ± 10 % noise | BOP default detections |
| Score | (AR_MSSD + AR_MSPD) / 2 | Official BOP19 AR |

Three bullets: **2 seeds per configuration · adopt only if better on validation AND test · x2 for screening, x4 for finals (150 epochs).**

**Say:**
- All comparisons on LM-O; then the winning recipe goes to YCB-V and T-LESS (1 seed there, because of time constraints).
- Validation is unoccluded, test is occluded. Winning on both protects against fitting one of them.
- Two seeds each: differences below about .003 are ties.
- Over 300 training runs. Every run, also the rejected ones, is in the report appendix.

**If asked:**
- *Is a 2-seed mean meaningful?* For small effects, no, and we call them ties. The conclusions rest on effects 5–20× the seed spread (dense + PnP +.064, pixel augmentation +.026, context crops −.030, no jitter −.028, ViT-L +.023).
- *Why not validate on LM-O?* LM-O is the test set; real LM images of the same objects are the clean validation. YCB-V and T-LESS validate on held-out synthetic scenes (no usable real validation here).

## Slide 6: C1 Pose output, direct regression vs dense heads + PnP (1:20), the biggest gain

**On the slide:** title "Regress the pose, or predict correspondences and solve it?". Native table (LM-O, x4):

| Pose output | Backbone | Val / test | VSD | MSSD | MSPD |
|---|---|---|---|---|---|
| Direct regression (baseline) | ViT-B/384 | .886 / .668 | .489 | .641 | .874 |
| + mask & XYZ heads as auxiliary losses, pose still regressed | ViT-B/384 | .892 / .693 | .518 | .674 | .887 |
| Dense heads + **PnP** | ViT-B/384 | .913 / .721 | .556 | .714 | .892 |
| Same network as below, **regression head** | ViT-L/512 | .897 / .705 | .534 | .689 | .891 |
| ⭐ Dense heads + **PnP** | ViT-L/512 | **.919 / .732** | **.568** | **.731** | **.896** |

Small print: PnP started from the regressed pose ties (.919 / .732); regressed rotation + PnP translation .921 / .727.
Figures: `img_dense_head_diagram.png` (top) and `img_regression_vs_pnp.png` (bottom or the next build step). Alternative or backup: `img_dense_predictions.png` (true and predicted mask and XYZ maps) and `chart_c1_pose_output.png`.

**Say:**
- The supervisor's idea: keep the ViT and add two dense heads. For every pixel: is it the object, and which 3D point of the object is it? Thousands of 2D–3D matches; PnP solves the pose geometrically.
- Two effects. First, the dense heads alone make the **regression** head better: +.025 test. 4,096 targets per crop instead of 9 numbers teach the backbone more geometry.
- Second, PnP on the same network adds +.027. Look where: MSSD +.042, VSD +.034, **MSPD only +.005**. PnP fixes the distance, not the 2D look.
- Figure: the regression and PnP boxes almost overlap in 2D, yet the regression head is 2.2 cm off, almost all along the line of sight; PnP is 0.3 cm off.
- Total over the baseline: +.064 test. Nothing else comes close.

**If asked:**
- *Why does PnP fix depth?* **Evidence:** the gain is almost all in MSSD and VSD; the figure's errors are along the line of sight. **Explanation:** regression must guess distance from apparent size. PnP gets it from geometry: the matched 3D points and how far apart they lie in the image fix the scale and the distance, given the camera intrinsics.
- *Why do dense heads help the regression head?* **Hypothesis**, consistent with the +.025: dense per-pixel supervision is a richer, spatially explicit signal, a form of multi-task regularisation of the shared backbone.
- *What about occlusion: wrong mask pixels?* **Evidence:** on LM-O test, 21 % of occluded object pixels are predicted visible, yet using the true visible mask instead changes AR by ≤ .001. RANSAC rejects bad matches, and the predicted XYZ under occluders is often still right (backup B3).
- *Cost?* The full ViT-L dense + PnP pipeline takes 157 ms per LM-O test image (ViT-B with 64×64 maps: 126 ms), against about 14 ms for the original-style regression pipeline without the detector (backup B9). Accuracy first.
- *Isn't dense + PnP already known?* Yes (GDR-Net, ZebraPose, SurfEmb). What's ours is getting both outputs from the same ViT that regresses the pose, and comparing them side by side.

## Slide 7: C2 Loss weights (1:00)

**On the slide:** title "Loss weights: XYZ matters, the mask does not". Formula line: **Loss = w_T·L_T + w_R·L_R + w_mask·BCE(mask) + w_XYZ·L1(XYZ)**. Native table (ViT-B dense + PnP, x2; ⭐ reference T 2, R 1, mask 1, XYZ 5 = .912 / .717):

| Weight | Values tried → val / test | Kept | Δ test, kept vs worst |
|---|---|---|---|
| **XYZ** | 0.2: .896 / .694 · 1: .905 / .703 · **5: .912 / .717** · 10: .911 / .715 | 5 | +.023 |
| **Rotation** | 0.5: .912 / .715 · **1: .912 / .717** · 2: .907 / .707 | 1 | +.010 |
| **Mask** | 0.5: .909 / .714 · **1: .912 / .717** · 2: .913 / .716 · 5: .912 / .717 | 1 (1–5 tie) | +.003 |
| **Translation** (direct regression) | 1: .873 / .653 · 2: .874 / .659 · **2 + occlusion rectangles: .882 / .661** | 2 + occlusion | +.006 (T alone) |

Figure: `chart_c2_loss_weights.png` (Δ AR against weight, val and test, one panel per loss).

**Say:**
- XYZ matters most: 0.2 → 5 gives +.023, then it saturates. PnP is only as good as its correspondences.
- Rotation weight 2 is the one clear loss, worse with both seeds (−.010 test), and again in depth: MSSD −.013, MSPD −.003.
- The mask weight doesn't matter between 1 and 5.
- Translation weight 2 helped direct regression, through depth again: MSSD +.011, MSPD +.002.

**If asked:**
- *Why does XYZ saturate at 5?* **Hypothesis:** the XYZ error is then close to the noise of the targets themselves (1.2 mm from the model surface on synthetic images, 3 mm on real ones), and more weight takes gradient from the other heads.
- *Why does rotation weight 2 hurt, and in depth?* **Evidence:** worse with both seeds; the regression head drops too (.887 / .685 against .892 / .690). **Hypothesis:** rotation is already accurate (MSPD ≈ .89), so more weight moves shared capacity, and the gradient share of the XYZ term, away from what limits us: XYZ quality and depth.
- *Why doesn't the mask weight matter?* **Evidence:** an oracle mask changes AR by ≤ .001. The mask only selects pixels for PnP, RANSAC removes the bad ones, and the task is easy at any weight.
- *Joint tuning?* No, one weight at a time around the reference, 2 seeds each. The flat curves didn't justify a joint search.

## Slide 8: C3 Symmetric objects (0:55)

**On the slide:** title "Symmetric objects: the loss and the targets must agree". Native table (LM-O test AR of three pose modes):

| Rotation loss / XYZ targets | Backbone, budget | PnP val / test | PnP from regressed pose | Regressed R + PnP t |
|---|---|---|---|---|
| Plain / plain | ViT-B, x2 | .911 / .718 | .719 | .716 |
| Symmetric / plain | ViT-B, x2 | .912 / .717 | .692 | .663 (seed b **.579**) |
| Symmetric / symmetric | ViT-B, x2 | .912 / .715 | .716 | .710 |
| Symmetric / plain | ViT-L, x4 | .919 / .730 | .682 | .638 |
| ⭐ Symmetric / **symmetric** | ViT-L, x4 | **.919 / .732** | **.732** | **.727** |

Figures: `img_symmetric_targets.png` (one eggbox and one glue crop with two equally correct XYZ labels) and `img_symmetry_failure.png` (plain targets: right rotation, 3°, but 30–48 cm wrong translation; symmetric targets: 0.5–0.7 cm). Alternative: `chart_c3_symmetry.png`.

**Say:**
- A symmetric object looks identical in two poses, so the same pixels have two correct XYZ labels (figure).
- The rotation loss already picks the closest symmetric pose; plain XYZ targets don't. The two heads can settle on **different** symmetric poses.
- PnP alone doesn't care, since the metrics forgive symmetric poses. But **mixing** the heads breaks: right rotation, XYZ from the other side, so the translation is off by 30–48 cm. One seed drops to .579.
- With symmetric targets the heads agree and every PnP mode is within .005.

**If asked:**
- *Why no gain from the symmetric rotation loss alone?* **Evidence:** −.003 / +.000 (regression), ±.001 (dense PnP). **Explanation:** only 2 of the 8 LM-O objects are symmetric and the metrics already forgive symmetric poses; the loss only stops the network averaging two answers.
- *Why keep the symmetric targets if ViT-B x4 was .006 lower on test?* On ViT-L, the final backbone, they're better on both (+.000 / +.001), and they make every pose mode stable, which matters for T-LESS (27 of 30 objects symmetric). The T-LESS plain-target comparison was paused for lack of GPUs: a limitation.

## Slide 9: C4 Pixel augmentation and occlusion (1:00)

**On the slide:** title "Bridging synthetic → real: the full augmentation set wins". Native table A (direct regression, x2):

| Pixel augmentation | Val / test | MSSD | MSPD |
|---|---|---|---|
| None | .842 / .627 | .573 | .866 |
| Noise only · blur only | .842 / .627 · .848 / .629 | — | — |
| Colour + blur + noise | .863 / .642 | — | — |
| `domain_gap` at p 0.8 (stronger) | .855 / .636 | .594 | .859 |
| ⭐ `domain_gap` at p 0.5 | **.873 / .653** | .617 | .868 |
| ⭐ + occlusion rectangles + T weight 2 | **.882 / .661** | — | — |

Line B (dense model, x2, reference ⭐ .912 / .717): more occlusion does not help: rectangles at p 0.8 .911 / .713 · bigger rectangles .910 / .717 · pasted real objects .912 / .713 · hidden pixels removed from the targets .912 / .714.
Figures: `img_augmentations.png` (augmentation examples) and `img_occlusion_rectangles.png` (the model fills in the object under the rectangles). Alternative: `chart_c4_pixel_aug.png`.

**Say:**
- We train on renders only, so the network must ignore camera effects it never sees there. Without augmentation: −.026 test, again in depth (MSSD −.045, MSPD −.002).
- One kind of perturbation alone is as bad as none; the full set at p 0.5 wins; stronger (p 0.8) is worse.
- Occlusion rectangles help direct regression a little together with T weight 2 (+.008 at x2, +.002 at x4).
- On the dense model, more or more realistic occlusion doesn't help: the network predicts the object under the rectangles (figure), and PnP with RANSAC copes with occlusion.

**If asked:**
- *Why does the full set beat single operations?* **Hypothesis:** the render-to-real gap is many things at once (noise, blur, colour response, compression). One operation covers one; the network leans on the others.
- *Why is p 0.8 worse?* **Hypothesis:** with 80 % of images corrupted, training drifts away from the fairly clean real test images. It's also the one variant that loses noticeably in 2D (MSPD −.009).
- *Why does no augmentation hurt depth and not 2D?* **Evidence:** MSSD −.045 against MSPD −.002. **Hypothesis:** distance comes from fine size and edge cues, exactly what blur and noise change between renders and photos; the coarse 2D position survives.
- *Doesn't the target mismatch hurt (the rectangles erase pixels but the targets still say "object")?* **Evidence (backup B3):** the model calls 96 % of the hidden pixels visible and predicts their XYZ almost as well as clean (4.9 against 4.8 mm), so the matches are geometrically right. Trained with corrected targets, it spots the rectangles (0.8 % called visible) but not real occluders (still 21 %), and AR doesn't change. Rectangles don't look like real objects.

## Slide 10: C5 Crop framing and box jitter (0:55)

**On the slide:** title "Keep the box visible: framing and jitter". Native table A (direct regression, x2):

| Crop | Val / test | VSD | MSSD | MSPD |
|---|---|---|---|---|
| ⭐ Square around the box, **black bands** outside | **.873 / .653** | .471 | .617 | .868 |
| Same square, image instead of bands | .812 / .622 | .430 | .573 | .862 |
| Context 1.25 × the box | .816 / .625 | .436 | .579 | .862 |
| Context 1.5 × the box | .814 / .621 | — | — | — |

Line B, box jitter in training (val / test): 0 %: .751 / .625 · 5 %: .858 / .650 · ⭐ **10 %: .873 / .653** · 15 %: .871 / .653 · 20 %: .863 / .650 · 30 %: .850 / .644.
Figures: `img_crop_framings.png` (one object, four framings) and `img_detector_boxes.png` (detector boxes vs true boxes: mean IoU .81; 86 % of box edges fall within the ±10 % training jitter). Alternatives: `chart_c5_crop_framing.png`, `chart_c5_box_jitter.png`.

**Say:**
- Surprising: showing **more of the image is worse**, by .03 test.
- Our translation targets are defined **relative to the box**: offsets in box units, depth from the box size. With black bands the network sees exactly where the box ends; with image around it, that edge disappears.
- Evidence: the loss is in depth (MSSD −.044, VSD −.040, MSPD −.006). And "image instead of bands, no margin" is as bad as 1.5× context: it isn't distraction, it's losing the box edge.
- Jitter: test boxes come from a detector (IoU .81 with the truth), so training must see imperfect boxes. 0 % costs .028 test; 5–20 % are within .003. ±10 % covers 86 % of real detector edges.

**If asked:**
- *Doesn't context help other methods (PViT-6D crops 1.2×)?* With box-relative targets the box edge is information. Methods whose targets don't depend on the box can use context. **Hypothesis**, not tested: context plus an encoded box outline would recover it.
- *Why is validation so harsh on 0 % jitter (−.122) but test only −.028?* Validation adds ±10 % box noise, so it rewards training at that noise. Judge jitter on test.
- *Crop source?* Training crops from the visible box vs the full (amodal) box: within .005, so the visible box is kept (backup B1).

## Slide 11: C6 Scaling: backbone, resolution, budget (0:55)

**On the slide:** title "Capacity helps, pixels alone do not". Native table (x4):

| Backbone / input | Direct regression val / test | Dense + PnP val / test |
|---|---|---|
| ViT-B/16, 384 px | .886 / .668 | .913 / .721 |
| ViT-B/16, 512 px | .884 / .672 | not run |
| ViT-B/16, 640 px | .888 / .670 | not run |
| ⭐ ViT-L/16, 512 px | .894 / .691 | **.919 / .732** |
| ViT-H/14, 518 px | **.898 / .700** | .918 / .732 (+42 % test time) |

Small print (ViT-B dense): budget x2 .912 / .717 · ⭐ x4 .913 / .721 · x8 .912 / .723 · dense maps ⭐ 64×64 .912 / .717 · 128×128 .911 / .717 (+55 % time).
Figure: `chart_c6_backbone.png`. Optional: `chart_c6_per_object.png` (per-object gain of ViT-L over ViT-B: eggbox +.041 … holepuncher −.015).

**Say:**
- More pixels alone don't help: ViT-B at 512 or 640 ties. More **capacity** does: ViT-L +.023, ViT-H +.032 for regression, again in depth (MSSD +.033 / +.046, MSPD +.012 / +.013).
- With dense + PnP the gain shrinks (+.011 for ViT-L) and ViT-H adds nothing: PnP already fixes much of what the bigger model was fixing.
- Longer training (x8) and finer maps (128) are ties: saturated on these axes.

**If asked:**
- *Why doesn't ViT-H beat ViT-L on the dense model?* **Evidence:** .918 / .732 against .919 / .732. **Hypothesis:** the remaining error isn't capacity but the synthetic-to-real gap and RGB's depth ambiguity. Supporting it: depth still adds +.044 (slide 14), and real training images add +.036 (ViT-B).
- *Is it resolution or capacity for ViT-L?* We never ran ViT-L at 384, so they aren't fully separated, but ViT-B at 512 / 640 doesn't move.
- *Why doesn't x8 help?* Validation is flat from x2 to x8; test +.004 then +.002, and the x8 gain comes from one seed. Diminishing returns on the same synthetic data.
- *Why not 128×128 maps?* No object moves by more than .006; the pose is limited by XYZ accuracy (about 5 mm), not the number of matches.

## Slide 12: C7 Test-time add-ons: ensembles, refiners, detector (0:45)

**On the slide:** title "Test-time add-ons: nothing improves the PnP poses". Native table:

| Add-on | Applied to | Δ test (val / test) | Verdict |
|---|---|---|---|
| ⭐ 2 seeds, poses averaged | ViT-L dense + PnP | .920 / .732 (+.001) | tiny gain, kept |
| 4 ViT-L models averaged | ViT-L dense + PnP | .920 / .733 | tie, 2× the models |
| ViT-L + ViT-B averaged | dense + PnP | .916 / .725 | worse |
| Own render-and-compare refiner | regression poses | +.018 / +.029 | helps |
| Own refiner | **PnP poses** (ViT-B) | +.002 / +.001 | no gain |
| CosyPose public refiner | regression poses | test −.053 | worse |
| Own detector (LW-DETR) | regression | test −.014 | worse |

Figure: `img_refiner_on_regression.png` (the refiner corrects 2.4–3.5 cm regression errors to 0.2–0.3 cm). Alternative: `chart_c7_test_time.png`.

**Say:**
- Seed ensembles give +.001: the seeds make the **same** mistakes.
- Our refiner fixes regression poses (figure: 3 cm → 0.3 cm, +.029) but not PnP poses. PnP already fixed what it would fix.
- The public CosyPose refiner and our own detector are worse; we keep the default detections and no refiner.

**If asked:**
- *Why don't ensembles help?* **Evidence:** +.001 at x4 (+.002 to +.004 at x2). **Explanation:** averaging removes random errors; ours are systematic (same synthetic data, same domain gap, same depth ambiguity).
- *Why does the refiner help regression poses and not PnP poses?* **Hypothesis:** an RGB render-and-compare refiner also judges distance from apparent size, so it corrects coarse depth errors but not PnP's smaller residual. A version trained on PnP-like noise (`cnxp`) did no better.
- *Why does CosyPose hurt?* **Evidence:** it doesn't refine errors below about 3° / 15 mm, and ours are already that small. It also uses another renderer and other crop conventions.
- *Why is your detector worse?* A small LW-DETR trained 50 epochs on synthetic images, against the BOP default detector. Box quality feeds our box-relative targets (slide 10).

## Slide 13: Final pipeline (0:35)

**On the slide:** title "The final recipe". One line under the figure: "Backbone: ViT-L for LM-O · ViT-B (384 px) for YCB-V and T-LESS, 1 seed (time constraints)". Figure `img_final_pipeline.png` (the LM-O version): RGB image → BOP default detector → square crop with black bands → ViT-L/16, 512 px, SWAG-pretrained, class token → mask + XYZ (64×64) → PnP-RANSAC + LM → average 2 seeds; optional box: + depth image (RGB-D). Training line: PBR only · `domain_gap` p 0.5 · occlusion rectangles · 10 % box jitter · symmetric rotation loss and XYZ targets · loss 2·L_T + 1·L_R + 1·BCE + 5·L1(XYZ) · x4, 150 epochs.

**Say:**
- Every winner from the last seven slides put together; each box has a slide behind it.
- The same recipe on all three datasets, no per-dataset tuning. What differs is the training size: **ViT-L for LM-O, ViT-B for YCB-V and T-LESS**, because of time constraints (their models with real images also had half the budget, x2).
- For the same reason, YCB-V and T-LESS have 1 seed, so no seed averaging there.

**If asked:**
- *Why not ViT-L everywhere?* Time: one ViT-L training on YCB-V or T-LESS takes many days on 4 GPUs. The ViT-L runs on both datasets are still training; the provisional YCB-V PBR-only number on slide 14 (.737\*) comes from one of them.

## Slide 14: Final results on LM-O, YCB-V, T-LESS (1:10)

**On the slide:** title "Results on three datasets". Native table (official BOP19 AR, default detections; in brackets VSD / MSSD / MSPD; rank among RGB entries of the public leaderboard):

| Dataset | RGB, PBR only | RGB, PBR + real | RGB-D (+ depth correction) | Best RGB entry |
|---|---|---|---|---|
| **LM-O** | **.732** (.568 / .731 / .896) · **13th of 55**, 3rd of the entries labelled PBR-only; ViT-L x4, 2 seeds | **.767** (.611 / .792 / .898), ViT-L x4, 1 seed · **3rd of 55** | .776 (.622 / .811 / .893), PBR only | .772 |
| **YCB-V** | **.737**\* (.634 / .716 / .860), ViT-L x4, 1 seed | **.830** (.765 / .842 / .882), ViT-B x2, 1 seed · **13th of 57** | .874 (.824 / .914 / .883), PBR + real | .877 |
| **T-LESS** | **.843** (.768 / .815 / .945), ViT-B x4, 1 seed · **2nd of 52**, best of all entries labelled PBR | .814 (.726 / .784 / .931), ViT-B x2, 1 seed | .868 (.802 / .860 / .941), PBR only | .856 |

Footnotes on the slide: "* provisional: training still running (epoch 122 of 150)" and "1 seed on YCB-V and T-LESS: time constraints".
Starting points (adapted original, direct regression): LM-O .668 · YCB-V .702 · T-LESS .762.
Figures: `chart_final_results.png` (bars per dataset and category, with the starting point and the best RGB entry as lines) and `img_depth_bias.png` (YCB-V depth error shifted by +2.4 %, LM-O centred). Optional: `img_qualitative_3datasets.png` (best / median / 90th-percentile / worst instance per dataset).

**Say:**
- The recipe gains on all three datasets: LM-O +.064, T-LESS +.081, YCB-V +.035 so far (provisional: that model is still training).
- Real training images take LM-O from .732 to .767 (3rd of 55 RGB entries), a separate category.
- **T-LESS ranks highest (2nd of 52).** Textureless parts: renders look like the real photos, so the synthetic-to-real gap is small. Evidence: real training images add only +.014 there (direct regression), and our PBR-only model (.843) beats our PBR + real one (.814), although it also had twice the training budget, so that comparison is only indicative. Shape is all there is, which is what the XYZ head learns; the symmetric targets handle its 27 symmetric objects.
- **YCB-V ranks lower.** Real YCB-V has a **depth bias** (figure): 89 % of objects come out too far, median +2.4 % (+20 mm), against 48 % on LM-O. A model trained on renders judges distance from apparent size, and in real YCB-V the objects look smaller than the ground truth says. Training on real images removes it: +.079 (direct regression), .830 with the dense model.
- Depth sensors add +.02 to +.04 to the models in the RGB-D column, again in MSSD (LM-O .731 → .811), not in MSPD (.896 → .893): the thread of the talk.

**If asked:**
- *Is T-LESS 2nd a fair claim?* Tied at .843 with the 2nd entry; only HccePose (.856) is higher. One seed, and the training data is read from submission names, so "best among PBR-labelled" can miss unlabelled PBR-only entries.
- *Why is your RGB-D gain smaller than for older methods?* The dense poses already have better distances, so depth has less to fix (+.01 to +.04 against +.08 to +.15 for regression poses).
- *Is the YCB-V depth bias an annotation error?* The ground truth fits the real depth images. The mismatch is between apparent size in RGB and annotated distance, consistent with a scale difference between the real objects and their scanned models. It can't be fixed without real images; accepted as a PBR-only limitation.

## Slide 15: Conclusion, answer to the problematic (0:55)

**On the slide:** title "Conclusion". Figure `chart_lmo_waterfall.png` (LM-O .668 → +.025 dense heads → +.028 PnP → +.011 ViT-L → .732). Text:
- **Problematic:** can a single-spacecraft regression ViT become an accurate multi-object 6D pose estimator on cluttered real scenes, trained on synthetic data only?
- **Answer: yes, with two conditions.**
  1. Adapting it is cheap: one shared network with an object class token and size-invariant translation gives .668 on LM-O.
  2. To be accurate, **direct regression is not enough**: its bottleneck is the distance along the line of sight. Dense mask + XYZ heads with PnP, a bigger backbone where time allowed, and a recipe that keeps the box geometry take it to **LM-O .732 (ViT-L) · T-LESS .843 (ViT-B, 2nd of 52 RGB) · YCB-V .737\* (ViT-L)**, trained only on synthetic images. Footnote: "* provisional: training still running".
- **What didn't help, and why:** ensembles, refiners on PnP poses, more occlusion, more pixels, longer training. None of them addresses depth or the synthetic-to-real gap.
- **Limitations:** 1 seed on YCB-V / T-LESS, and ViT-B for their final models (time constraints) · YCB-V depth bias in the PBR-only setting · T-LESS plain-target comparison paused · no Jetson measurement.
- **Next:** finals with 2 seeds on all datasets, the EPFL report (due 1 Jan 2027), then a publication.

**Say:**
- Repeat the problematic word for word, then answer it in one sentence: "Yes. The transfer works, but accuracy comes from turning the regression network into a correspondence network and keeping the box geometry intact."
- One sentence of lesson: what helps is what improves distance; what doesn't help doesn't touch it.
- "Thank you. Questions?"

---

# Part E: Backup slides (after a "Backup" divider; shown only when asked)

## B1 Object conditioning, per-object networks, crop source

| Option | Val / test | Note |
|---|---|---|
| Per-object heads (x2) | n/a / .650 | reference for the token |
| ⭐ Class token (x2 / x4) | .877 / .655 · n/a / .666 | +.005 test |
| Heads + token (regression, x2) | .875 / .660 | validation worse |
| Heads + token on the dense model (x2) | .909 / .714 | worse on both |
| One network per object (LM-O, x4 in total) | .879 / .669 | validation worse |
| One network per object (T-LESS) | .845 / .736 against .878 / .762 | clearly worse |
| One network per object (YCB-V) | .674 / .713 against .691 / .698 | test better, validation worse |
| Crops from the amodal box / a mix of both | test .648 / .652 against .653 | ≈ |

Why: one shared network sees every object's data and shares features between similar objects (strongest on T-LESS); separate networks each get far fewer steps.

## B2 Early design ablations (direct regression, x2, LM-O test AR, both seeds)

| Component | Kept | Alternative |
|---|---|---|
| Rotation target | apparent: .655 / .655 | absolute: .546 / .548 (**−.108**) |
| Depth target | size-invariant: .655 / .655 | original (legacy): .610 / .625 (**−.038**; large objects lose most: driller .79 → .70) |
| Pretraining | SWAG: .655 / .655 | from scratch: .516 / .517 (**−.138**) |
| Input size | 384 px | 224 px: −.023 |

These justify keeping the original's apparent rotation and pretraining.

## B3 Occlusion-target diagnostic (ViT-B dense, x2)

- Rectangles at inference: 96 % of the hidden object pixels called visible; XYZ median error 4.9 mm against 4.8 mm clean. Figure `img_occlusion_rectangles.png`.
- LM-O test: 17 % of object pixels occluded; 21 % of those called visible (4 % of the predicted mask). AR .716 / .717 as predicted, .715 / .717 with the true visible mask.
- Trained with corrected targets: rectangles recognised (0.8 % called visible), real occluders still 21 %, AR unchanged.

## B4 The four pose modes, and the seed collapse

ViT-L dense x4: regression head .897 / .705 · PnP .919 / .732 · PnP from the regressed pose .919 / .732 · regressed R + PnP t .921 / .727. Plain targets (ViT-L): PnP from the regressed pose .882 / .682, regressed R + PnP t .826 / .638. ViT-B seed b, regressed R + PnP t: .579 against .710 for seed a (eggbox and glue). Figure `img_symmetry_failure.png`; chart `chart_c3_symmetry.png`.

## B5 Training budget and dense map size

Figure `chart_backup_budget.png`. Validation is flat from x2 to x8; test .717 → .721 → .723 (PnP). Time per image: 64×64 maps 126 ms, 128×128 195 ms.

## B6 PBR + real training

- Direct regression with real LM images: test +.020 (.681). The validation gain is inflated: real validation views are about 5° from real training views.
- Dense + PnP with real images (ViT-B x2): .753, +.036 over PBR-only dense and +.072 over regression with real images.
- YCB-V: +.079 from real images (regression); dense .830. T-LESS: +.014 (regression); dense x2 .814, below PBR-only x4 .843.
- LM-O final recipe with real images (ViT-L x4, 1 seed): **.767** (.611 / .792 / .898), +.036 over the same recipe on PBR only; 3rd of 55 RGB entries. Its regression head alone: .721.

## B7 RGB-D depth correction

The depth image corrects only the distance along the line of sight, in 3–5 ms per image. LM-O .732 → .776 (seed pair), YCB-V .830 → .874, T-LESS .843 → .868. LM-O trained with real images: .767 → .776 (1 seed), level with PBR only: real images and the depth sensor don't add up. The other dense poses gain +.02 to +.04; regression poses gained +.08 to +.15. LM-O RGB-D .776 is level with GDRNPP RGB-D (.775), below HiPose (.799).

## B8 Leaderboard context (LM-O and YCB-V read 8 Dec 2026, T-LESS 4 Dec)

The 12 best entries of every page are RGB-D (LM-O .861, YCB-V .958, T-LESS .918). Best RGB entries: LM-O .772 (IL-Pose), YCB-V .877, T-LESS .856 (HccePose). Best entries labelled PBR-only: LM-O .745 (RADet+PFA), YCB-V .729 (ZebraPoseSAT), T-LESS .815. The training data is read from submission names.

## B9 Speed (context only, not a claim)

Original-style regression model in TensorRT fp16 on an A100: 5.3 / 9.3 / 14.2 / 24.0 ms for 1 / 4 / 8 / 16 objects (network + crops, without the detector). Final ViT-L dense + PnP: 157 ms per LM-O image with the detector; ViT-H 223 ms. The Jetson measurement was dropped with the change of scope (18 Nov).

## B10 Seed noise and the adoption rule

Two seeds of the ViT-B dense model at x2: validation .910 / .914, test .716 / .717. Changes under about .003 are ties; adoption needs a better 2-seed mean on validation and test.

## B11 The thread in one chart

Figure `chart_thread_mssd_vs_mspd.png`: for ten changes, the change in AR-MSSD (3D) against AR-MSPD (2D). Every change that matters moves MSSD 3–20× more than MSPD. Use it if asked "why is depth the bottleneck?", or move it into the main talk after slide 2 if time allows.

---

# Part F: Figure catalogue

All files are in `figures/`, PNG, 1300–3000 px wide, white background. "Slide" = where it is used.

| File | Slide | What it shows | Caption to use |
|---|---|---|---|
| `img_pose_example_lmo.png` | 0, 3 | LM-O photo; ground-truth (green) and predicted (pink dashed) 3D boxes of 8 objects; close-ups with errors | "Final model on a typical LM-O test image (green: truth, pink: prediction)" |
| `img_speed_spacecraft.png` | 1, 3 | SPEED spacecraft image with its box | "FastPose-ViT's original task: one spacecraft" |
| `img_datasets.png` | 2 | One test image each of LM-O, YCB-V and T-LESS | "Three BOP datasets" |
| `img_pbr_vs_real.png` | 2 | Synthetic training render next to a real LM-O test photo | "Train on renders, test on photos" |
| `img_metric_depth_ambiguity.png` | 2 (or B11) | Same pose moved 5 % farther: 4 px apart in the image, 51 mm apart in 3D | "Depth is invisible in 2D: MSPD vs MSSD" |
| `img_baseline_diagram.png` | 4 | Baseline: detector → crops → one ViT with class token → linear head → poses | "Baseline: FastPose-ViT for all objects" |
| `img_val_vs_test.png` | 5 | Validation crops (unoccluded LM) against test crops (occluded LM-O) | "Validation vs test" |
| `img_dense_head_diagram.png` | 6 | ViT with regression head + decoder → mask, XYZ → PnP | "Dense heads on the same ViT" |
| `img_regression_vs_pnp.png` | 6 | Three instances: truth, regression head, PnP; errors 2.2–2.5 cm vs 0.3–0.5 cm, mostly along the view | "Regression misjudges distance, PnP doesn't" |
| `img_dense_predictions.png` | 6 (or B4) | Crop, true and predicted mask, true and predicted XYZ, for 4 objects | "What the dense heads predict" |
| `chart_c1_pose_output.png` | 6 (alt.) | AR, VSD, MSSD, MSPD of the five pose outputs | "Gain is in VSD and MSSD" |
| `chart_c2_loss_weights.png` | 7 | Δ AR against weight for XYZ, rotation and mask | "Loss weights" |
| `img_symmetric_targets.png` | 8 | Eggbox and glue crops with two equally correct XYZ labels | "Symmetric object: two correct labels" |
| `img_symmetry_failure.png` | 8 | Regressed R + PnP t with plain vs symmetric targets: 30–48 cm vs 0.5–0.7 cm | "Plain targets break the hybrid pose" |
| `chart_c3_symmetry.png` | 8 (alt.) | AR of three pose modes for five configurations | "Loss and targets must agree" |
| `img_augmentations.png` | 9 | Training crops through jitter, standard and `domain_gap` augmentations | "Pixel augmentations" |
| `img_occlusion_rectangles.png` | 9, B3 | Crops with rectangles; true mask; predicted mask and XYZ fill the rectangles | "The model sees through the rectangles" |
| `chart_c4_pixel_aug.png` | 9 (alt.) | Test AR of 8 augmentation settings | "Pixel augmentation" |
| `img_crop_framings.png` | 10 | One object: black bands / image instead / 1.25× / 1.5× context | "Crop framings" |
| `img_detector_boxes.png` | 10 | IoU of detector vs true boxes (mean .81); edge offsets, 86 % within ±10 % | "Detector boxes are imperfect" |
| `chart_c5_crop_framing.png` | 10 (alt.) | AR, VSD, MSSD, MSPD of three framings | "More image is worse, in depth" |
| `chart_c5_box_jitter.png` | 10 (alt.) | Test and validation AR against box jitter | "Box jitter" |
| `chart_c6_backbone.png` | 11 | Test AR per backbone, regression vs dense + PnP | "Capacity, not pixels" |
| `chart_c6_per_object.png` | 11 (opt.) | Per-object Δ, ViT-L vs ViT-B (dense) | "Where ViT-L helps" |
| `chart_c7_test_time.png` | 12 (alt.) | Δ test AR of seven add-ons | "Test-time add-ons" |
| `img_refiner_on_regression.png` | 12 | Refiner before/after on regression poses: 2.4–3.5 cm → 0.2–0.3 cm | "The refiner fixes regression poses" |
| `img_final_pipeline.png` | 13 | Full pipeline with training recipe | "Final pipeline (LM-O)" |
| `chart_final_results.png` | 14 | AR per dataset and category, starting point and best RGB entry; YCB-V PBR-only hatched (provisional) | "Results on three datasets" |
| `img_depth_bias.png` | 14 | Relative depth error: LM-O centred (−0.1 %), YCB-V shifted (+2.4 %) | "YCB-V depth bias" |
| `img_qualitative_3datasets.png` | 14 (opt.) | Best / median / 90th percentile / worst instance per dataset (final models; YCB-V model trained with real images) | "Typical successes and failures" |
| `chart_lmo_waterfall.png` | 15 | LM-O .668 → .732 in steps | "Where the +.064 comes from" |
| `chart_thread_mssd_vs_mspd.png` | B11 (or after 2) | Δ MSSD vs Δ MSPD of ten changes | "The bottleneck is depth" |
| `chart_backup_budget.png` | B5 | AR against training budget | "Training budget" |

---

# Part G: Chart data (to rebuild any chart natively in Google Slides)

All values are LM-O test AR unless stated (2-seed means).

- **Thread (Δ MSSD, Δ MSPD):** depth correction +.080, −.003 · ViT-H vs ViT-B (regression) +.046, +.013 · dense + PnP vs regression head (ViT-L) +.042, +.005 · ViT-L vs ViT-B (regression) +.033, +.012 · T weight 2 +.011, +.002 · R weight 2 −.013, −.003 · augmentation p 0.8 −.023, −.009 · no jitter −.040, −.010 · image instead of bands −.044, −.006 · no augmentation −.045, −.002.
- **Waterfall:** .668 → +.025 → +.028 → +.011 → .732.
- **Loss weights (Δ val, Δ test vs kept):** XYZ 0.2 (−.016, −.023), 1 (−.007, −.014), 5 (0, 0), 10 (−.001, −.002) · R 0.5 (.000, −.002), 1 (0, 0), 2 (−.005, −.010) · mask 0.5 (−.003, −.003), 1 (0, 0), 2 (+.001, −.001), 5 (.000, .000).
- **Symmetry:** see the slide 8 table.
- **Pixel augmentation (val, test):** see the slide 9 table.
- **Box jitter %:** 0, 5, 10, 15, 20, 30 → test .625, .650, .653, .653, .650, .644; val .751, .858, .873, .871, .863, .850.
- **Backbone:** see the slide 11 table.
- **Budget (ViT-B dense):** PnP test .717 / .721 / .723, val .912 / .913 / .912; regression head test .690 / .693 / .698, val .892 at all three.
- **Per object, ViT-L vs ViT-B dense (own MSSD/MSPD score, test):** eggbox +.041, cat +.014, can +.012, ape +.011, driller +.009, glue +.009, duck +.003, holepuncher −.015.
- **Test-time Δ test:** refiner on regression poses +.029 · 4 ViT-L averaged +.001 · 2 seeds averaged +.001 · refiner on PnP poses +.001 · ViT-L + ViT-B −.006 · own detector −.014 · CosyPose −.053.
- **Final results:** see the slide 14 table.

---

# Part H: Maintenance (for Pablo, in the repository; the slide-making assistant can ignore this part)

## Runs still training

| Number | Run (job) | Expected end (Swiss time, from 2026-12-08) | Where the number appears |
|---|---|---|---|
| YCB-V ViT-L x4, PBR only | `ycbv-m18x4-densesymx5l-002` | training Thu 12-10 ~04:00 to Sat 12-12 ~21:00, + ~2 h evaluation | .737\* in Part A (5), key numbers, slides 13–15; `chart_final_results.png` |
| T-LESS ViT-L x4, PBR only | `tless-m18x4-densesymx5l-003` | Thu 12-10 ~20:00 to Sat 12-12 ~11:00, + ~5 h evaluation | not on the slides now; if it beats ViT-B's .843: key numbers, slides 13–15, B6, B7; chart |

When a run finishes: (1) take its official AR and VSD / MSSD / MSPD from `RUN/<variant>/eval_det_pnp/eval/*/scores_bop19.json` (also recorded in `RESULTS.md`); (2) replace .737\* and its footnotes; (3) if the ViT-L number beats the current one in its cell, it becomes the headline (T-LESS: currently ViT-B .843); (4) update `FINAL` in `scripts/make_charts.py` (set `provisional` to False) and rerun it; (5) re-read the leaderboard rank for the new number (pages in `RESULTS.md`, "Where we stand"); (6) the provisional YCB-V score (.737, epoch 122) was computed on dev on 2026-12-08 (`$NAS_HOME/results/claude_tools/eval_partial.sh`); the final one replaces it. The rank claims, "T-LESS 2nd" and the YCB-V reasoning, must be re-checked against the final numbers.

## Checks already resolved

- LM-O ViT-L x4 PBR + real (2026-12-08): finished, .767; with depth .776. Filled in on slide 14, B6, B7 and the chart.
- B2 metric (2026-12-05): the early-ablation numbers are official LM-O test AR with the default detections at x2, both seeds (paper Table "Targets and pre-training"). Values are in B2.
- MSSD / MSPD breakdowns: recomputed as 2-seed means from the score files (2026-12-05). They replace the seed-a values of the first draft.
- Detector-box statistics (`img_detector_boxes.png`): all 1,445 LM-O test instances have a detection; mean IoU .811 with the visible box; 86.5 % of box edges within ±10 %.

## How to regenerate the figures (repository root, in the dev job)

```bash
.venv/bin/python presentation/scripts/make_charts.py                              # charts, no data needed
PYTHONPATH=. .venv/bin/python presentation/scripts/make_images.py copy           # copied paper/vis figures
PYTHONPATH=. .venv/bin/python presentation/scripts/make_images.py cpu            # images from data and saved predictions
PYTHONPATH=. .venv/bin/python presentation/scripts/make_images.py gpu            # dense predictions (GPU) + diagrams
PYTHONPATH=. .venv/bin/python vis/paper_qualitative.py qualitative --out_dir /tmp/q \
  --csv lmo=RUNS/lmo-m18x4-densesymx5l-001/densesymx5l/eval_det_pnp/fastposevitmo_lmo-test.csv \
        ycbv=RUNS/ycbv-m18x2-densesymx5real-001/densesymx5real/eval_det_pnp/fastposevitmo_ycbv-test.csv \
        tless=RUNS/tless-m18x4-densesymx5-001/densesymx5/eval_det_pnp/fastposevitmo_tless-test.csv
# then copy /tmp/q/qualitative.png to presentation/figures/img_qualitative_3datasets.png
```

`RUNS` = `$NAS_HOME/outputs/FastPose-ViT/runs`. Per-instance errors are cached in `presentation/.cache/` (not in git). The colours are set in `scripts/style.py` (`ACCENT`). When the YCB-V and T-LESS ViT-L runs finish, the qualitative figure can be regenerated with their PnP CSVs (PBR only).
