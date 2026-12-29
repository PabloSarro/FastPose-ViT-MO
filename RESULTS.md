_Last updated 2026-12-29 (PnP-only ViT-L finished; before: XYZ sweep at translation weight 1, PnP-only head, consistency loss). Tables are sorted best → worst by Δ validation (ties: Δ test; rows without validation: Δ test), at the largest budget the rows share; unfinished rows are at the bottom. ⏳ = running or queued; epochs are given as seed a / seed b._

## 🏆 Winning configuration (LM-O, RGB, PBR only)

**`densesymx5l` + PnP: ViT-L/512 with dense heads, x4 → val .919 / test .732. With the two seeds' poses averaged: .920 / .732.**

Highest ensemble scores, neither better than the winner on both: validation, four ViT-L models averaged (🥇 in G, .920 / .733); test, two ViT-L and two ViT-H models with matches pooled (.919 / .734). Both need twice the models.

The backbone question is closed (2026-12-03): dense ViT-H/518 (`densesymx5h`, .918 / .732) is not better than ViT-L on both scores, so ViT-L stays.

Markers in every table: **🏆** in the winning configuration · **🥇** best of its table, but not in the winner · **⏳** still running.
Margin = winner minus the next best option (val / test). A negative number means the other option wins on that score; the winner stays unless the other is better on both (adoption rule). Exceptions: the refiner `cnxp` (slightly better on both, but within noise and from one seed) and the four-model ensemble (higher by .0001 / .0005, counted as a tie, with twice the models; decided 2026-11-28). Only the pose output, backbone, symmetric targets and ensemble were compared on ViT-L; the other settings carry over from ViT-B or direct-regression runs.

**Network**

| Setting | 🏆 Winner | Margin | Next best | Measured on | Table |
|---|---|---|---|---|---|
| Pose output | Dense mask + XYZ heads, PnP (`pnp_init` ties) | +.022 / +.027 | Regression head of the same network | ViT-L dense x4 | B |
| Backbone and input | ViT-L/16, 512 px | +.001 / −.000 | ViT-H/14, 518 px (42 % slower at test time) | dense x4 | B, E |
| Dense output size | 64×64 mask and XYZ maps | +.001 / −.001 | 128×128 (55 % slower at test time) | ViT-B dense x2 | B |
| Object conditioning | Class token | +.004 / +.003 | Heads + token | ViT-B dense x2 | F |
| Networks | One shared network | +.004 / −.003 | One per object | ViT-B regression x4 | F |

**Training**

| Setting | 🏆 Winner | Margin | Next best | Measured on | Table |
|---|---|---|---|---|---|
| Crop framing | Square box, black bands | +.057 / +.028 | Context crop 1.25× | ViT-B regression x2 | A |
| Pixel augmentation | `domain_gap`, p 0.5 | +.010 / +.011 | Colour + blur + noise | ViT-B regression x2 | A |
| T weight 2 + occlusion rectangles | Both on | +.004 / +.002 | Neither | ViT-B regression x4 | C |
| Box jitter | 10 % | +.003 / +.001 | 15 % | ViT-B dense x2 | Jitter |
| Symmetric XYZ targets | On | +.000 / +.001 | Off | ViT-L dense x4 (ViT-B x4 favoured off by .003 / .006) | D |
| XYZ loss weight | 5 | +.001 / +.002 | 10 | ViT-B dense x2 | C |
| Training budget | x4, 150 epochs | +.001 / −.002 | x8 | ViT-B dense | B |
| Symmetric rotation loss | On | +.001 / −.002 | Off | ViT-B dense x2 | D |
| Occlusion on the dense model | Default rectangles and targets | +.000 / +.002 | Hidden pixels removed from targets | ViT-B dense x2 | A |
| Rotation loss weight | 1 | +.000 / +.002 | 0.5 | ViT-B dense x2 | C |
| Mask loss weight | 1 | −.001 / +.001 | 2 | ViT-B dense x2 | C |
| Crop source | `bbox_visib` | n/a / +.001 | Mix with `bbox_obj` | ViT-B regression x2 | F |

**Test time**

| Setting | 🏆 Winner | Margin | Next best | Measured on | Table |
|---|---|---|---|---|---|
| Seed ensemble (2× test time) | 2 seeds, PnP poses averaged | −.000 / −.000 (tie) | 4 ViT-L models averaged (4× test time) | ViT-L dense x4 | G |
| Detector | Default (GDRNPP-PBR) | n/a / +.014 | Own LW-DETR | ViT-B regression x4 | G |
| Refiner | None | −.002 / −.001 (within noise) | Own refiner `cnxp` | ViT-B dense x2, one seed | G |

### Top 3 configurations

Single trained models, PBR only, best budget of each. Ensembles are in G (the winner's averaged seed pair: .920 / .732; four ViT-L models averaged: .920 / .733), PBR + real under Different Leaderboard.

| Rank | Configuration | Budget | Val | Test | Δ vs `tlwocc` same budget | Open |
|---|---|---|---|---|---|---|
| 🏆 1 | **`densesymx5l`**: ViT-L/512, dense heads (XYZ 5, symmetric targets), PnP | x4 | .919 | .732 | +.033 / +.064 | closed |
| 🥈 2 | `densex5l`: ViT-L/512, dense heads (XYZ 5), PnP | x4 | .919 | .730 | +.032 / +.062 | −.000 / −.001 vs rank 1 |
| 🥉 3 | `densesymx5h`: ViT-H/518, dense heads (XYZ 5, symmetric targets), PnP | x4 | .918 | .732 | +.032 / +.064 | −.001 / +.000 vs rank 1, 223 ms per image against 157 |

Best ViT-B: `densex5` + PnP, .913 / .721 at x4 (x8 gives .912 / .723: not better on both).

### Where we stand on the BOP leaderboard (LM-O and YCB-V read 2026-12-08, T-LESS 2026-12-04)

Source: the three public pages https://bop.felk.cvut.cz/leaderboards/pose-estimation-bop19/{lm-o,ycb-v,t-less}/ (6D localization of seen objects, official BOP19 AR). Rows per page: LM-O 119 (55 RGB), YCB-V 118 (57 RGB), T-LESS 107 (52 RGB). The pages have no training-data or detection column: "PBR only" below is read from the submission names, so it can miss details. Times are the page's, measured on other hardware. Our test AR uses the BOP default detections.

- **The 12 best rows of every page are all RGB-D** (LM-O .861, YCB-V .958, T-LESS .918 at the top). Our category is RGB, so the fair comparison is with the RGB rows.
- **Our RGB-D numbers** (dense-model poses + depth correction, 2026-12-04, table in Different Leaderboard B): LM-O .776 (PBR only; the PBR + real ViT-L model also gives .776), YCB-V .874 (PBR + real, one seed) and T-LESS .868 (PBR only, one seed). On the PBR-trained RGB-D list for LM-O read 2026-11-14 (not re-read), .776 is level with GDRNPP (.775), below HiPose .799, RADet+PFA .797 and GPose2023 .794.

| Dataset | Our RGB score | Best RGB, PBR only (by name) | Best RGB, any training | Where we sit |
|---|---|---|---|---|
| LM-O, PBR only | **.732** (ViT-L x4, final; .7323 with the seed pair) | .745 (RADet+PFA-PBR-RGB) | .772 (IL-Pose) | **13th of 55 RGB rows** (tied with HccePose ResNet34 .732; ahead of ZebraPoseSAT .729, GDRNPP .713); 3rd among the 13 rows labelled PBR only |
| LM-O, PBR + real | **.767** (ViT-L x4, `densesymx5lreal`, one seed); .753 (ViT-B x2, `densex5real`, two seeds) | — | .772 | .767: **3rd of 55 RGB rows** (behind IL-Pose .772 and HccePose .768, ahead of HGBPose .765); .753: 6th (between .755 and .748) |
| YCB-V, PBR only | **.730** (ViT-L x4, final, one seed; provisional .737 at epoch 122) | .729 (ZebraPoseSAT, default detections 2023) | .877 | **32nd of 57 RGB rows** (between .752 and .729); above every row labelled PBR only |
| YCB-V, PBR + real | **.830** (ViT-B x2, `densesymx5real`, one seed) | — | .877 | **13th of 57 RGB rows** (tied at .830; .833 is 10th); among the RGB rows labelled PBR + real only MRPE .843 is higher |
| T-LESS, PBR only | **.854** (ViT-L x4, `densesymx5l`, one seed, final); .843 (ViT-B x4, `densesymx5`, one seed) | .815 (ModalOcclusion-RGB, pbr) | .856 (HccePose) | **2nd of 52 RGB rows** (only .856 is higher; page read 2026-12-04); above every row labelled PBR |
| T-LESS, PBR + real | **.814** (ViT-B x2, `densesymx5real`, one seed) | — | .856 | **9th of 52 RGB rows**; among the RGB rows labelled PBR + real only GenFlow .823 is higher. Below our PBR-only x4 model (.843, twice the budget) |

The YCB-V and T-LESS PBR-only numbers are final (150 epochs), each from one seed.

Caveats on the ranks: (1) "3rd among PBR-only" counts only rows whose name says PBR; rows without a training label (IL-Pose .772, HccePose .768, HGBPose .765 on LM-O, ...) may also be PBR-only, so the true rank can be lower. (2) Positions among all RGB rows (any training data) are in the table; on YCB-V the provisional .737 is above the best PBR-only-labelled row (.729); the top 12 needs .832. (3) The YCB-V PBR-only score is from a checkpoint before the end of training and may still change (the T-LESS ViT-B model went from .810 at epoch 22 to .843 at the end): the in-training validation score (regression head, `BOP/Validation/score`) of the finished LM-O runs went from .931 (epoch 49) to .966 (epoch 150) for ViT-L and from .884 (epoch 22) to .950 for ViT-B, with a dip at the learning-rate restart around epoch 75. That score is not the test AR, so the size of the final gain is unknown.

### YCB-V and T-LESS: the winner's recipe, both target styles (ViT-L/512, x4, 2 seeds)

Val = noisy-box score on `val_pbr` (synthetic: neither dataset has a usable real validation here), test = official BOP19 AR with the default detections. PnP, ViT-L/512, x4, PBR only, 64×64 maps. Launched 2026-11-29 09:00 CET with 8 jobs. **Cut on 2026-12-01 (user): only seed a of `densesymx5l` per dataset keeps running; the other 6 jobs are paused** (`docs/PAUSED_RUNS.md`). Deadline set by the user: 2026-12-08.

| Config | Symmetric XYZ targets | YCB-V val / test | T-LESS val / test | Verdict |
|---|---|---|---|---|
| `densesymx5l` + PnP, seed a | On (the LM-O winner) | val .938 / test **.730** (150 ep, `ycbv-m18x4-densesymx5l-004`; regression head .926 / .702) | val .947 / test **.854** (150 ep, `tless-m18x4-densesymx5l-005`; regression head .931 / .810) | ✅ both finished: YCB-V +.032 test over direct regression (.698); T-LESS best RGB result so far, +.012 test over ViT-B x4 (.843); one seed |
| `densesymx5` + PnP (ViT-B/384, x4, seed a) | On | not run | val .932 / test **.843** (regression head .910 / .790) | ✅ second-best T-LESS RGB result, behind ViT-L (+.080 test over direct regression, .763 at x2); one seed |
| `densesymx5real` + PnP (ViT-B/384, x2, seed a, **PBR + real**, 25 % real) | On | val .857 / test **.830** (regression head .840 / .807) | val .902 / test **.814** (regression head .874 / .787) | ✅ +.066 / +.037 test over direct regression with real images (.764 / .777); on T-LESS below the PBR-only x4 row above (.843, twice the budget); one seed |
| `densesymx5l` + PnP, seed b | On | paused at ep 23 | paused at ep 16 | paused |
| `densex5l` + PnP, seeds a / b | Off | paused at ep 34 / 31 | paused at ep 13 / 12 | paused: comparison not run |
| ⏳ `nhx1l` (PnP head only, no regression head, mask and XYZ weight 1), seed a | Off | launched 2026-12-29 (`ycbv-m18x4-nhx1l-001`), ref .938 / .730 | launched 2026-12-29 (`tless-m18x4-nhx1l-001`), ref .947 / .854 | open; not part of the report due 2027-01-01 |
| Earlier direct regression, ViT-B/384 (reference) | — | n/a / .698 (x4, older recipe) | n/a / .763 (x2, current recipe) | reference, compare on test only |

**Provisional scores of 2026-12-02** (official BOP19 AR with the default detections, PnP, from the checkpoint of the epoch shown, mid-schedule so the learning rate is still high; not for decisions): YCB-V ViT-L epoch 49: **.700** (VSD .605, MSSD .681, MSPD .815); T-LESS ViT-B epoch 22: **.810** (VSD .724, MSSD .773, MSPD .933). References (final, direct regression, test only): YCB-V .698 (x4), T-LESS .763 (x2). T-LESS ViT-L not evaluated. The T-LESS ViT-B run finished at .843 (table above).

**Provisional score of 2026-12-08** (same evaluation, not for decisions): YCB-V ViT-L epoch 122: **.737** (VSD .634, MSSD .716, MSPD .860), +.037 since epoch 49; direct regression (final, x4) .698.

**Update 2026-12-13:** the YCB-V ViT-L run finished (val .938, test .730); its row below is the old estimate. **Update 2026-12-24:** the T-LESS ViT-L run finished on 2026-12-14 (val .947, test .854).

**Running, state of 2026-12-08 10:15 CET.** Both runs slowed down again overnight (YCB-V from ~100 to ~215 min per epoch, T-LESS from ~80 to ~125 to 155); the shared storage was also full at 04:30. Times are the end of training in Swiss time; add the evaluation. "Full speed" = the best speed the run has held for hours, never interrupted; "recent" = its last 6 to 12 epochs. Both ViT-L runs have mostly run below full speed (cause not established; YCB-V and T-LESS slowed since 12-02).

| Run | Epochs | Training ends, full speed | Training ends, recent speed | + evaluation |
|---|---|---|---|---|
| LM-O ViT-L x4, PBR + real | 150 / 150 | finished Mon 12-07, 03:57 (with evaluation) | — | done: test .767 |
| YCB-V ViT-L x4, PBR only | 124 / 150 | Wed 12-09, ~10:00 | Thu 12-10, ~04:00 (yesterday's speed) to Sat 12-12, ~21:00 (this morning's) | ~2 h |
| T-LESS ViT-L x4, PBR only | 112 / 150 | Thu 12-10, ~02:00 | Thu 12-10, ~20:00 (last 12 epochs) to Sat 12-12, ~11:00 (last epoch) | ~5 h |

### Most helpful so far (Δ val / Δ test)

1. Dense heads + PnP (`densex5`):
    1. +.030 / +.056 @x2
    2. +.026 / +.053 @x4
    3. +.024 / +.046 @x8
    4. T-LESS (PBR only, x4, `densesymx5`, one seed): test .843, +.080 over direct regression (.763, x2)
2. Bigger backbone:
    1. ViT-H/518:
        1. +.016 / +.031 @x2
        2. +.011 / +.032 @x4 (x8 stopped)
    2. ViT-L/512:
        1. +.008 / +.025 @x2
        2. +.008 / +.024 @x4
        3. +.008 / +.023 @x8 (seed a only; b dropped)
    3. ViT-L/512 on the dense model (`densesymx5l`), **new best (.919 / .732)**:
        1. +.033 / +.064 @x4 over `tlwocc`
        2. +.007 / +.011 @x4 over `densex5`
    4. ViT-H/518 on the dense model (`densesymx5h`), .918 / .732: +.032 / +.064 @x4 over `tlwocc`, −.001 / +.000 against ViT-L
3. Own refiner on direct-regression poses:
    1. +.018 / +.029 @x4
    2. **No gain** on PnP poses (does not stack with 1.)
4. Dense heads as auxiliary losses only (no PnP):
    1. +.009 / +.029 @x2
5. T weight 2 + occlusion:
    1. +.009 / +.007 @x2
    2. +.004 / +.002 @x4
    3. +.003 / +.004 @x8;
6. PBR + real (separate category):
    1. test +.020 LM-O, +.079 YCB-V, +.014 T-LESS @x2 (direct regression)
    2. Dense + PnP with real images (`densesymx5real`) @x2: YCB-V .830 (+.066), T-LESS .814 (+.037) over direct regression with real images, one seed
    3. `densex5` + PnP: LM-O test +.072 over direct regression with the same real images (.753) @x2
    4. The winner with real images (`densesymx5lreal`, ViT-L): LM-O test .767 @x4, +.036 over PBR only, one seed
7. Seed ensemble of `densex5` (2D–3D matches of both seeds pooled into one PnP), twice the test time:
    1. +.002 / +.004 @x2
    2. +.001 / +.002 @x4
    3. `densesymx5l`, poses averaged: +.001 / +.001 @x4 (.920 / .732)
    4. Four ViT-L dense models averaged: +.001 / +.001 @x4 (.920 / .733), 4× test time

Everything else (pixel-aug variants, stronger or target-corrected occlusion on the dense model, XYZ weight 10, 128×128 dense maps, heads + token on the dense model, x8 instead of x4 for `densex5`, context crops, jitter ≠ 10–15 %, crop source, per-object networks, ViT-B at 512/640, mask or rotation loss weights other than 1, ensembles of different models, own detector, CosyPose) is a tie or worse.

### References per budget (LM-O, val / test, 2-seed means)

> 🏆 **Winner:** `densesymx5l` + PnP, .919 / .732 at x4.

| Reference recipe | x2 | x4 | x8 |
|---|---|---|---|
| 🏆 **Best so far: `densesymx5l` + PnP (`densex5` + symmetric XYZ targets, ViT-L/512)** | — | .919 / .732 | — |
| Best ViT-B: `densex5` + PnP (`tlwocc` + mask/XYZ heads, XYZ weight 5) | .912 / .717 | .913 / .721 | .912 / .723 |
| Current: `tlwocc` (ViT-B/384, class token, `domain_gap` p 0.5, sym. rot. loss, 10 % jitter, T weight 2 + occlusion aug) | .882 / .661 | .886 / .668 | .888 / .677 |
| Previous (= current without T weight 2 + occlusion): `symtok2x`+`base` / `tok4x` / `base8x` | .873 / .653 ¹ | .883 / .666 ² | .885 / .673 |

¹ mean of 4 runs (2 seeds of `symtok2x` + 2 of its re-train `base`).
² `tok4x` has no symmetric rotation loss.

### Helped!
#### A. Occlusion & pixel augmentation

**On the dense model, ref `densex5` x2**

> 🏆 **Winner here:** the default rectangles with unchanged targets (`densex5`).

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🏆 **`densex5` (reference)** | Rectangles p 0.5, up to 4 of up to 30 % of the side; targets unchanged | ref (.912 / .717) | ref (.913 / .721) | ref (.912 / .723) | reference · best |
| `densex5ochide` | Pixels under the rectangles removed from the mask and XYZ targets | −.000 / −.002 (.912 / .714) | TBD | TBD | Target mismatch test: ❌ no gain |
| `densex5ocut` | Also pastes another object's pixels over the crop, p 0.5; they leave the mask / XYZ targets | −.000 / −.003 (.912 / .713) | TBD | TBD | Prioritary. ❌ no gain |
| `densex5op8` | Occlusion rectangles with p 0.8 instead of 0.5 | −.002 / −.003 (.911 / .713) | TBD | TBD | Prioritary. ❌ no gain |
| `densex5ocmask` | Pixels under the rectangles removed from the mask target only | −.002 / −.003 (.910 / .714) | TBD | TBD | Target mismatch test: ❌ no gain |
| `densex5noaug` | No pixel augmentation (rectangles and T weight 2 kept) | not needed; delete failed at first, job no longer listed (`lmo-m18-densex5noaug-001`, 2026-12-14) | — | — | Dropped by the user; result not to be used |
| `densex5obig` | Up to 6 rectangles of up to 40 % of the side, instead of 4 and 30 % | −.002 / +.000 (.910 / .717) | TBD | TBD | Prioritary. ❌ no gain |

**On direct regression, ref previous recipe x2**

> 🏆 **Winner here:** `domain_gap` p 0.5 with black bands (previous recipe), plus the occlusion rectangles (`occl`).

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🏆 **`occl`** | Occlusion aug: erase 1–4 random rectangles (10–30 % of side), p 0.5 | +.003 / +.000 (.876 / .654) | in `tlwocc` (C) | in `tlwocc` (C) | ≈ alone · ✅ with T×2 (C) |
| 🏆 **Previous recipe (reference)** | `domain_gap` p 0.5, black bands, no occlusion | ref (.873 / .653) | — | — | reference |
| `augsimple` | Colour + blur + noise | −.010 / −.011 (.863 / .642) | — | — | ❌ |
| `augcolor` | Colour jitter only | −.013 / −.009 (.860 / .645) | — | — | ❌ |
| `augstrong` | `domain_gap` with p 0.8 (default 0.5) | −.018 / −.017 (.855 / .636) | — | — | ❌ |
| `augblur` | Blur only | −.025 / −.024 (.848 / .629) | — | — | ❌ |
| `augnoise` | Noise only | −.031 / −.026 (.842 / .627) | — | — | ❌ |
| `augnone` | No pixel augmentation | −.031 / −.026 (.842 / .627) | — | — | ❌ |
| `ctx125` | Context crop, square 1.25× box | −.057 / −.028 (.816 / .625) | — | — | ❌ |
| `ctx15` | Context crop, square 1.5× box | −.059 / −.032 (.814 / .621) | — | — | ❌ |
| `ctx` | Context crop: image around the box instead of black bands | −.061 / −.032 (.812 / .622) | — | — | ❌ |

**Analysis: occlusion rectangles vs dense targets** (trained `densex5` x2, seeds a / b, evaluation only, 2026-11-25). The rectangles erase image pixels, but the mask and XYZ targets still mark them visible.

- With the rectangles added at inference, the models call 96 / 96 % of the erased object pixels visible (clean image: 96 / 96 %), and predict their XYZ about as well (4.9 mm median error vs 4.8 mm).
- Validation PnP score: clean .910 / .914, occluded .905 / .909, occluded with the erased pixels removed using the ground truth .906 / .911.
- LM-O test: 17 % of object pixels are occluded; 21 % of those are called visible (4 % of the predicted mask). AR .716 / .717 as is, .716 / .717 without them, .715 / .717 with the true visible mask.
- **Trained with corrected targets** (`densex5ochide` / `densex5ocmask`, 2 seeds each, 2026-11-27): the same rectangles added at inference are now recognised (0.8 % of the erased object pixels called visible, was 96 %), but on the real LM-O occlusions nothing changes (21 % of occluded object pixels still called visible, as `densex5`).
- **Conclusion:** the mismatch costs nothing measurable at test time, and correcting the targets does not help (table above). Spotting the noise rectangles does not carry over to real occluders.

#### B. Dense heads (mask + XYZ) + PnP — ref: `tlwocc` at the same budget

> 🏆 **Winner here:** dense heads + PnP on ViT-L/512 (`densesymx5l`). `pnp_init` is higher by only .0001 / .0003 and counts as a tie; PnP is kept because `pnp_init` drops sharply without symmetric XYZ targets.

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| `densesymx5l` `dr_rot_pnp_t` | `densesymx5l` runs: regressed rotation + PnP translation | — | +.035 / +.059 (.921 / .727) | — | ≈ (val above PnP, test below) |
| `densesymx5h` `dr_rot_pnp_t` | `densesymx5h` runs: regressed rotation + PnP translation | — | +.034 / +.061 (.921 / .729) | — | ≈ (val above PnP, test below) |
| `densesymx5l` `pnp_init` | `densesymx5l` runs: PnP started from the regressed pose | — | +.033 / +.064 (.919 / .732) | — | ✅ ties PnP |
| 🏆 **`densesymx5l` + PnP** | `densesymx5` + ViT-L/512 | — | +.033 / +.064 (.919 / .732) | — | ✅ winner (+.007 / +.011 vs `densex5`) |
| `densesymx5h` `pnp_init` | `densesymx5h` runs: PnP started from the regressed pose | — | +.032 / +.064 (.919 / .732) | — | ≈ its PnP |
| `densex5l` + PnP | `densex5` + ViT-L/512 | — | +.032 / +.062 (.919 / .730) | — | ✅ just behind the winner (−.000 / −.001) |
| `densesymx5h` + PnP | `densesymx5` + ViT-H/518 (4 GPUs) | — | +.032 / +.064 (.918 / .732) | — | ❌ vs the winner: −.001 / +.000, 42 % slower at test time. +.008 / +.017 over `densesymx5` (ViT-B) |
| `densex5` + PnP | PnP-RANSAC + LM on the predicted mask + XYZ, XYZ w5 | +.030 / +.056 (.912 / .717) | +.026 / +.053 (.913 / .721) | +.024 / +.046 (.912 / .723) | ✅ best ViT-B |
| `densesymx5` `pnp_init` | PnP started from the regressed pose (sym. XYZ targets, w5) | +.030 / +.055 (.912 / .716) | +.024 / +.047 (.910 / .715) | — | ≈ PnP |
| `densex5d128` + PnP | `densex5` with 128×128 mask / XYZ maps instead of 64×64 | +.028 / +.057 (.911 / .717) | — | — | ❌ vs `densex5`: −.001 / +.001, 55 % slower |
| `densesymx5` `dr_rot_pnp_t` | Regressed rotation + PnP translation (sym. XYZ targets, w5) | +.028 / +.050 (.911 / .710) | +.024 / +.045 (.910 / .713) | — | ≈ (< PnP) |
| `dense` + PnP | PnP on the predicted mask + XYZ, XYZ w1 | +.022 / +.043 (.905 / .703) | — | — | ✅ (< w5) |
| `densesymx5l` DR | `densesymx5l` runs: pose from the regression head | — | +.011 / +.037 (.897 / .705) | — | ✅ (< PnP); test above ViT-H |
| `densesymx5h` DR | `densesymx5h` runs: pose from the regression head | — | +.008 / +.040 (.895 / .708) | — | ✅ (< PnP); highest test of any regression head |
| `densex5` DR | Dense heads as auxiliary losses only (pose still from the regression head), XYZ w5 | +.009 / +.029 (.892 / .690) | +.005 / +.026 (.892 / .693) | +.004 / +.022 (.892 / .698) | ✅ (< PnP) |
| `tlwocc` (reference) | Direct regression, no dense heads | ref (.882 / .661) | ref (.886 / .668) | ref (.888 / .677) | reference |

**Analysis: dense output size, 64 vs 128** (2 seeds each, x2, 2026-11-29)

- PnP: validation −.001 (seed a +.002, seed b −.005), test +.001 (+.002, +.000). Not better on both, and smaller than the gap between the two `densex5` seeds on validation (.004).
- No object moves by more than .006 on test; the regression head is unchanged (−.000 / +.001).
- `pnp_init` is lower with 128 on both means (−.013 / −.019). `dr_rot_pnp_t` is too, but its test score depends on the seed (see D).
- Time per image on the LM-O test: 126 → 195 ms. **64 stays.**

**Analysis: training budget of `densex5`** (2 seeds each, 2026-11-28)

> 🏆 **Winner here:** x4. x8 is lower on validation and higher on test, so it does not replace x4.

| Pose | x2 | 🏆 x4 | x8 |
|---|---|---|---|
| PnP | .912 / .717 | .913 / .721 | .912 / .723 |
| Regression head | .892 / .690 | .892 / .693 | .892 / .698 |

- Validation is flat from x2 to x8. Test rises by .004 (x2 to x4), then .002 (x4 to x8).
- x8 against x4: validation −.001, test +.002, and the test gain comes from seed b only (a: −.001, b: +.006). By the adoption rule x4 stays, and a dense ViT-L run at x8 is not justified by this.

#### C. Loss weights (total = w_T·L_T + w_R·L_R + w_mask·BCE + w_XYZ·L1)

**T weight 2 + occlusion, ref previous recipe**

> 🏆 **Winner here:** T weight 2 + occlusion augmentation.

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🏆 **`tlwocc`** | T weight 2 + occlusion aug (previous recipe: `symtok2x`+`base` / `tok4x` / `base8x`) | +.009 / +.007 (.882 / .661) | +.004 / +.002 (.886 / .668) | +.003 / +.004 (.888 / .677) | ✅ adopted |
| `tlw` | T weight 2 only | +.001 / +.005 (.874 / .659) | in `tlwocc` | in `tlwocc` | ≈ alone |
| Previous recipe (reference) | T weight 1, no occlusion | ref (.873 / .653) | ref (.883 / .666) | ref (.885 / .673) | reference |

**XYZ weight, ref `tlwocc`**

> 🏆 **Winner here:** XYZ weight 5.

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🏆 **`densex5` + PnP** | XYZ weight 5 | +.030 / +.056 (.912 / .717) | +.026 / +.053 (.913 / .721) | +.024 / +.046 (.912 / .723) | ✅ best |
| `densex10` + PnP | XYZ weight 10 | +.029 / +.054 (.911 / .715) | TBD | TBD | ❌ keep 5 (0.2 < 1 < 5 ≳ 10) |
| `dense` + PnP | XYZ weight 1 | +.022 / +.043 (.905 / .703) | — | — | ✅ (< w5) |
| `densexl` + PnP | XYZ weight 0.2 | +.014 / +.033 (.896 / .694) | — | — | ❌ (< w1) |
| `tlwocc` (reference) | No dense heads | ref (.882 / .661) | ref (.886 / .668) | ref (.888 / .677) | reference |

**Mask and rotation weights, ref `densex5` x2**

> 🏆 **Winner here:** mask weight 1, rotation weight 1. Mask weight 2 is higher on validation only.

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| `densex5m20` | Mask weight 2 | +.001 / −.001 (.913 / .716) | TBD | TBD | Low priority, do at x2 only. ≈ no gain (test lower) |
| 🏆 **`densex5` (reference)** | Mask weight 1, R weight 1 | ref (.912 / .717) | ref (.913 / .721) | ref (.912 / .723) | reference · ✅ kept |
| `densex5m50` | Mask weight 5 | −.000 / +.000 (.912 / .717) | TBD | TBD | Low priority, do at x2 only. ≈ tie |
| `densex5r05` | R weight 0.5 (new flag `--rotation_loss_weight`) | −.000 / −.002 (.912 / .715) | TBD | TBD | Low priority, do at x2 only. ❌ |
| `densex5m05` | Mask weight 0.5 | −.003 / −.003 (.909 / .714) | TBD | TBD | Low priority, do at x2 only. ❌ |
| `densex5r20` | R weight 2 | −.005 / −.009 (.907 / .707) | TBD | TBD | Low priority, do at x2 only. ❌ worse with both seeds |

**Analysis: mask and rotation weights** (2 seeds each, x2, PnP, 2026-11-27)

- Rotation weight 2 is the only clear effect: lower with both seeds on validation (−.004 / −.007) and test (−.010 / −.008). It also lowers the regression head's own pose (.887 / .685, `densex5` .892 / .690).
- The mask weight changes nothing measurable between 1 and 5 (within ±.001 on both means); 0.5 is .003 lower.
- No weight beats 1 on both validation and test by the 2-seed means, so 1 / 1 stays.
- `pnp_init` and `dr_rot_pnp_t` are not used to judge these runs: with the symmetric rotation loss and non-symmetric XYZ targets their test score swings by up to .09 between seeds, following the eggbox / glue (see D).

**Translation weight with dense heads, ref `densex5` x2** (w_T 2; launched 2026-12-13, 1 seed each, user)

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| `densex5t1` | Translation weight 1 | −.003 / −.004 (.909 / .713) | — | — | 1 seed (`lmo-m18-densex5t1-001`); ref 2-seed mean .912 / .717 |
| `densex5t5` | Translation weight 5 | −.001 / −.001 (.911 / .716) | — | — | ≈ · 1 seed (`lmo-m18-densex5t5-002`) |
| `densex2w` | XYZ weight 2 (translation weight 2; compare with `densex5`, XYZ 5) | +.000 / −.001 (.912 / .716) | — | — | ≈ · 1 seed (`lmo-m18-densex2w-001`) |

A second seed of w_T 1 (`lmo-m18-densex5t12-001`) was started by mistake and stopped after about a minute.

**XYZ weight with translation weight 1** (ViT-B dense x2, PnP, 1 seed each, 2026-12-16 to 18, user; for the presentation's Exp 2 / Exp 3)

| XYZ weight | 0.2 | 1 | 2 | 5 | 10 | 15 | 20 | 30 | 50 |
|---|---|---|---|---|---|---|---|---|---|
| Val | .897 | .903 | .909 | .909 | .911 | .915 | .913 | .915 | .911 |
| Test | .692 | .704 | .706 | .713 | .716 | **.723** | .718 | .721 | .720 |

The score rises up to about 15 and is flat from there (differences of 15 to 50 are within one-seed noise). Not adopted in the final models (they keep 5).

**Experiment 3: XYZ weight, PnP head only (no regression head, `--no_regression_head`)** (ViT-B dense x2, mask weight 1, one seed each, launched 2026-12-21 20:30, user)

| XYZ weight | 0.5 | 1 | 5 | 15 | 30 |
|---|---|---|---|---|---|
| Val / test | .913 / .717 (`lmo-m18-nhx05-001`) | .913 / .720 (`lmo-m18-nhx1-001`) | .913 / .717 (`lmo-m18-nhx5-001`) | .911 / .718 (`lmo-m18-nhx15-001`) | .908 / .717 (`lmo-m18-nhx30-002`, resumed from epoch 38) |
| Val / test, seed b | .910 / .719 (`lmo-m18-nhx052-001`) | .912 / .722 (`lmo-m18-nhx12-001`) | .912 / .720 (`lmo-m18-nhx52-001`) | .910 / .719 (`lmo-m18-nhx152-001`) | .910 / .715 (`lmo-m18-nhx302-001`) |
| 2-seed mean, val / test | .912 / .718 | .912 / .721 | .912 / .718 | .910 / .718 | .909 / .716 |

**Experiment 3: mask weight, PnP head only** (ViT-B dense x2, XYZ weight 1, two seeds each, launched 2026-12-21 to 23, user)

| Mask weight | 0.25 | 0.5 | 1 (ref) | 2 | 5 |
|---|---|---|---|---|---|
| Val / test, seed a | .915 / .722 (`lmo-m18-nhm025-001`) | .912 / .718 (`lmo-m18-nhm05-001`) | .913 / .720 (`lmo-m18-nhx1-001`) | .911 / .716 (`lmo-m18-nhm2w-001`) | .910 / .708 (`lmo-m18-nhm5-001`) |
| Val / test, seed b | .912 / .718 (`lmo-m18-nhm0252-001`) | .915 / .723 (`lmo-m18-nhm052-001`) | .912 / .722 (`lmo-m18-nhx12-001`) | .914 / .722 (`lmo-m18-nhm2w2-001`) | .910 / .711 (`lmo-m18-nhm52-001`) |
| 2-seed mean, val / test | .913 / .720 | .914 / .720 | .912 / .721 | .912 / .719 | .910 / .709 |

Mask weight 1 stays: 0.25 and 0.5 are within .001 test of it (inside seed noise), 0.5 has .002 higher validation but .0005 lower test, so it does not meet the adoption rule. Weights 2 and 5 are lower on test; 5 is clearly worse (−.012). Rotation and translation weights do not exist in this model (no regression head).

**Heads and consistency loss** (ViT-B dense x2, PnP, 1 seed each, 2026-12-18 to 20, user; ref `densex5` / `densesymx5` 2-seed means)

| Config | Change | Val / test | Verdict |
|---|---|---|---|
| `densex5rt0` | PnP head only (rotation and translation weight 0) | .911 / .722 (ref .912 / .717) | tie by the rule (test higher, validation not), 1 seed |
| `densesymx5c1` | Reprojection consistency, weight 1 | .024 / .012 | ❌ training diverged (implementation, not a result of the idea) |
| `densesymx5c5` | weight 5 | .000 / .000 | ❌ diverged |
| `densesymx5c25` | weight 25 | .087 / .062 | ❌ diverged |
| `densesymx5c100` | weight 100 | .002 / .001 | ❌ diverged |
| `densex15` | both heads, XYZ 15, T 2 (launched 2026-12-20) | — (`lmo-m18-densex15-001`) | stopped after a few minutes (user), no result |
| `densex15rt0` | PnP head only, XYZ 15 (launched 2026-12-20) | — (`lmo-m18-densex15rt0-001`) | stopped after a few minutes (user), no result |
| `densex1t12` | both heads (1,1,1,1), seed b (seed a: `densex1t1`, .903 / .704) | .908 / .705 (2-seed mean .905 / .705) | Exp 2 heads comparison (`lmo-m18-densex1t12-001`) |
| `densex1rt0`, `densex1rt02` | PnP head only, (0,0,1,1), 2 seeds (resumed after failing at epochs 138 / 127) | +.006 / +.014 vs both heads: val .914 / .908 (mean .911), test .722 / .716 (mean .719; VSD .554, MSSD .710, MSPD .892) | ✅ better on validation and test: PnP-only wins Exp 2 (`lmo-m18-densex1rt0-002`, `...rt02-002`) |

The first consistency launch (same four weights, unclamped error, no warm-up) also diverged and was stopped at about epoch 110. `densex5r0` / `densex5t0` (one regression loss off) were stopped after a few epochs (user).

#### D. Symmetry — ref: the same run without the symmetric term

> 🏆 **Winner here:** symmetric rotation loss on, and symmetric XYZ targets on.

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| `densesym` + PnP | Symmetric XYZ targets, XYZ w1, ref `dense` | +.001 / +.007 (.906 / .710) | — | — | ✅ at w1 |
| 🏆 **`densex5` vs `densex5nosymrot`** | Symmetric rotation loss on the dense model (Δ = with − without) | +.001 / −.002 (with .912 / .717, without .911 / .718) | — | — | ≈ kept on for PnP (without it: val lower, test higher) · without it all PnP modes agree |
| 🏆 **`densesymx5l` vs `densex5l`** | Symmetric XYZ targets on ViT-L/512, ref `densex5l` (Δ = with − without) | — | +.000 / +.001 (with .919 / .732, without .919 / .730) | — | ✅ kept on (better on both, very small margin) |
| `densesymx5` + PnP | Symmetric XYZ targets, XYZ w5, ref `densex5` (without them `pnp_init` / `dr_rot_pnp_t` collapse on eggbox/glue: −.02 to −.07) | −.000 / −.001 (.912 / .715) | −.003 / −.006 (.910 / .715) | — | ≈ x2 · ❌ x4 |
| `symtok2x` | Symmetric rotation loss (min over object symmetries), ref `tok2x` | −.003 / +.000 (.874 / .655) | — | — | ⚠️ val lower, test tied (kept on by default) |

**Experiment 4: PnP head only with symmetric XYZ targets, backbone and budget** (`nhs1` = ViT-B/384, `nhs1l` = ViT-L/512; mask and XYZ weight 1, no regression head, two seeds each, launched 2026-12-24, user)

The symmetric pose of each crop is the one whose XYZ map is closest to the predicted map (`--dense_symmetry_choice xyz`), so no regressed rotation is needed. Budgets: x2 = 1/4, x4 = 1/2, x8 = the full training set per epoch.

| Val / test | Reference | Seed a | Seed b | 2-seed mean |
|---|---|---|---|---|
| ViT-B x2 (1/4) | `nhx1`, same without symmetric targets: .912 / .721 | .911 / .716 (`lmo-m18-nhs1-001`) | .910 / .715 (`lmo-m18-nhs12-001`) | .910 / .716 (−.002 / −.005): ❌ not adopted |
| ViT-B x4 (1/2) | `densex5`, both heads: .913 / .721 | stopped at epoch 73 of 150 (`lmo-m18x4-nhs1-001`) | stopped at epoch 53 of 150 (`lmo-m18x4-nhs12-001`) | |
| ViT-B x8 (full) | `densex5`, both heads: .912 / .723 | stopped at epoch 11 of 150 (`lmo-m18x8-nhs1-001`) | stopped at epoch 2 of 150 (`lmo-m18x8-nhs12-001`) | |
| ViT-L x4 (1/2) | `densesymx5l`, both heads: .919 / .732 | stopped at epoch 3 of 150 (`lmo-m18x4-nhs1l-001`) | stopped at epoch 2 of 150 (`lmo-m18x4-nhs1l2-001`) | |

The x2 drop is largest on the two symmetric objects (both seeds, 2026-12-24): test AR eggbox .436 → .418 and glue .720 → .700; noisy-validation MSSD recall eggbox .826 → .783 and glue .707 → .701. The six asymmetric objects average −.001 on test. The x4 and x8 runs were stopped on 2026-12-25 for this reason (user); no scores.

**Why it does not help on LM-O** (diagnostic on the four x2 models, ~420 synthetic and 200 real validation crops per object): the plain model already tells the two symmetric versions apart (it predicts the labelled one in 99–100 % of the eggbox / glue crops), so there is no ambiguity to remove. With the symmetric loss it picks either version about half the time (44–53 %), and its XYZ error to the closest version is 5–8 % higher on synthetic validation (eggbox .0144 → .0155, glue .0210 → .0222) and about equal on real validation. Single maps do not mix the two versions. Not tested on T-LESS, where the symmetric poses are often truly indistinguishable.

**Experiment 4b: PnP head only with plain XYZ targets at x4** (mask and XYZ weight 1, no regression head, two seeds each, launched 2026-12-25, user)

| Val / test | Reference | Seed a | Seed b | 2-seed mean |
|---|---|---|---|---|
| ViT-B/384 x4 (`nhx1`) | `nhx1` x2: .912 / .721; `densex5` x4, both heads: .913 / .721 | .913 / .721 (`lmo-m18x4-nhx1-001`) | .912 / .722 (`lmo-m18x4-nhx12-001`) | .913 / .721: ≈ tie with x2 (+.0002 on both) |
| ViT-L/512 x4 (`nhx1l`) | `densesymx5l` x4, both heads: .919 / .732 | .917 / .729 (`lmo-m18x4-nhx1l-001`) | .918 / .731 (`lmo-m18x4-nhx1l2-001`) | .918 / .730 (−.002 / −.002): ❌ not adopted |

ViT-B: twice the budget improves only synthetic images (2-seed means, 2026-12-26): final validation XYZ L1 .0219 → .0207 and `val_pbr` score (GT boxes) .969 → .975, while real validation and test stay the same (.9124 / .7209 → .9126 / .7211).

ViT-L (2-seed means, 2026-12-29): .9177 / .7300 against .9192 / .7315 for the winner `densesymx5l` (−.0015 on both), so the winner stays. The gap is about as large as the difference between two seeds (.0015 / .0018 here). `densesymx5l` differs in three things (regression head, symmetric XYZ targets, XYZ weight 5); against `densex5l` (.9188 / .7301: regression head, plain targets, XYZ weight 5) it is −.0012 / −.0001. Per object on test, the largest gap to the winner is eggbox (.458 against .468); glue is equal (.732). Over PnP-only ViT-B x4, ViT-L gains +.005 / +.009. On synthetic validation (`val_pbr`, GT boxes) PnP-only is higher: .982 against .980.

**Analysis: symmetric rotation loss on the dense model** (2 seeds each, x2, 2026-11-27)

> 🏆 **Winner here:** with the symmetric rotation loss (PnP and the regression head barely change).

| Pose mode | 🏆 With the loss (`densex5`) | Without (`densex5nosymrot`) | Without − with |
|---|---|---|---|
| `pnp_init` | .887 / .692 | .911 / .719 | +.024 / +.027 |
| `dr_rot_pnp_t` | .845 / .663 | .911 / .716 | +.066 / +.052 |
| Regression head | .892 / .690 | .891 / .692 | −.001 / +.002 |
| PnP | .912 / .717 | .911 / .718 | −.001 / +.002 |

- For PnP and the regression head of the dense model the loss changes less than the two `densex5` seeds differ. On direct regression (`symtok2x`) it was .003 lower on validation and tied on test.
- It matters for the two modes that start from the regressed pose. With it, and without symmetric XYZ targets, the regressed rotation and the XYZ map can settle on different symmetric poses of eggbox / glue: `densex5` seed b scores .579 test in `dr_rot_pnp_t`, seed a .710. Without the loss both seeds score .715 to .717.
- So the loss and the targets should agree: both symmetric (`densesymx5`) or neither (`densex5nosymrot`).
- ViT-L x4 confirms it (2026-11-28): without symmetric targets (`densex5l`), `pnp_init` and `dr_rot_pnp_t` drop to .882 / .682 and .826 / .638, against .919 / .732 and .921 / .727 with them (`densesymx5l`).

#### E. Backbone & input size — ref: `tlwocc` at the same budget (224 px: ref `tok4x`)

> 🏆 **Winner:** ViT-L/512, used on the dense model. ViT-H/518 is best for direct regression; on the dense model it ties ViT-L (−.001 / +.000, table B) and is slower.

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🥇 **`vith518`** | ViT-H/14 at 518 px (4 GPUs) | +.016 / +.031 (.898 / .692) | +.011 / +.032 (.898 / .700) | stopped, seed a at ep 34 (11-25) | ✅ best for direct regression; on the dense model it ties ViT-L (B) |
| 🏆 **`vitl512`** | ViT-L/16 at 512 px (2 GPUs) | +.008 / +.025 (.891 / .686) | +.008 / +.024 (.894 / .691) | +.008 / +.023 (.896 / .700), seed a only (b dropped) | ✅ in the winner (dense model) |
| `vitb640` | ViT-B/16 at 640 px | −.003 / +.006 (.880 / .667) | +.001 / +.003 (.888 / .670) | stopped at ep 16 / 17 (11-25) | ❌ x2 · ✅ x4 (in noise) |
| `tlwocc` (reference) | ViT-B/16 at 384 px | ref (.882 / .661) | ref (.886 / .668) | ref (.888 / .677) | reference |
| `vitb512` | ViT-B/16 at 512 px | −.000 / −.000 (.882 / .661) | −.002 / +.004 (.884 / .672) | not launched (fails at x4) | ≈ x2 · ❌ x4 |
| `r224tok4x` | ViT-B/16 at 224 px (previous recipe) | — | n/a / −.023 (n/a / .643) | — | ❌ |

#### F. Object conditioning, crop source, one network per object (token first: best where validation exists; test-only rows by test)

> 🏆 **Winner here:** one shared network with an object class token, crops from `bbox_visib` (the references have no row of their own).

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🏆 **`tok2x` / `tok4x`** | Object class token instead of per-object heads (ref `dg2x` / `dg4x`) | n/a / +.005 (.877 / .655) | n/a / +.005 (n/a / .666) | — | ✅ adopted (M4) · best |
| `both2x` | Heads + token (ref `tok2x`) | −.002 / +.006 (.875 / .660) | — | — | ❌ val worse (test better) |
| M16 per-object | One network per object (8 nets, same total samples as x4; ref `tok4x`) | — | −.004 / +.003 (.879 / .669) | — | ❌ (val worse) |
| `densex5both` | `densex5` with per-object heads + token: pose and dense outputs per object (ref `densex5` x2) | −.004 / −.003 (.909 / .714) | — | — | ❌ worse on both (seed a ties, seed b worse) |
| `bmix2x` | Mix of both crop sources (ref previous recipe) | n/a / −.001 (n/a / .652) | — | — | ≈ (test only) |
| `bobj2x` | Train crops from `bbox_obj` (amodal) instead of `bbox_visib` (ref previous recipe) | n/a / −.005 (n/a / .648) | — | — | ❌ (test only) |

#### G. Test-time add-ons — ref: the poses they start from

**On the dense model's PnP poses**

> 🥇 **Best here:** pooled seed pair of `densex5`; the winner uses the ViT-L ensemble (next table).

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🥇 **Seed ensemble, matches pooled** | 2D–3D matches of both `densex5` seeds in one PnP | +.002 / +.004 (.914 / .720) | +.001 / +.002 (.914 / .723) | TBD | ✅ best `densex5` ensemble (val tied with averaging); superseded by ViT-L |
| Seed ensemble, poses averaged | The two `densex5` seed models, their PnP poses averaged (ensembles: ref one `densex5` of the same budget) | +.002 / +.002 (.914 / .719) | +.001 / +.001 (.914 / .722) | TBD | ✅ small gain, ×2 test time |
| `cnxp` (best of `cnxs`/`cnxp`/`cnxq`) | Own refiners on `densesym` PnP poses (seed a); `cnxp` = trained on PnP-like noise, 4 iterations | +.002 / +.001 (.907 / .708) | — | — | ❌ no gain on PnP poses |
| No add-on (reference) | One dense model, its own PnP poses | ref | ref | ref | reference |
| 4 dense models, averaged | 2 seeds of `densex5` + 2 of `densesymx5` | — | ±.000 / ±.000 (.913 / .721) | — | ≈ |
| `densex5` + `densesymx5`, averaged | Two target styles, poses averaged (pairs a–a, b–b) | — | −.001 / −.001 (.912 / .720) | — | ≈ |
| 4 dense models, pooled | 2 seeds of `densex5` + 2 of `densesymx5`, matches pooled | — | −.003 / −.002 (.910 / .718) | — | ❌ |
| `densex5` + ViT-H, averaged | With the ViT-H/518 direct-regression pose (weaker model, .692 test) | −.003 / −.005 (.910 / .712) | — | — | ❌ |
| `densex5` + `densesymx5`, pooled | `densex5` + `densesymx5` pairs (a–a, b–b), matches pooled (loss mostly on glue) | — | −.004 / −.004 (.909 / .717) | — | ❌ |
| `densex5` + ViT-L, averaged | With the ViT-L/512 direct-regression pose (weaker model, .691 test) | — | −.006 / −.008 (.907 / .712) | — | ❌ |

**On the ViT-L dense models, ref one `densesymx5l` x4**

> 🏆 **Winner:** the two `densesymx5l` seeds' poses averaged, .920 / .732. The four-model average (🥇, .920 / .733) is higher by only .0001 / .0005 and needs twice the models, so the seed pair stays (decided 2026-11-28).

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🥇 **4 ViT-L models, averaged** | 2 seeds of `densesymx5l` + 2 of `densex5l` | — | +.001 / +.001 (.920 / .733) | — | ✅ highest score; 4× test time |
| `densex5l` seed pair, matches pooled | Both `densex5l` seeds in one PnP | — | +.001 / +.001 (.920 / .733) | — | ≈ tie with the winner |
| 🏆 **Seed pair, poses averaged** | Both `densesymx5l` seeds, PnP poses averaged | — | +.001 / +.001 (.920 / .732) | — | ✅ winner (small gain) |
| `densesymx5l` + `densex5l`, averaged | Pairs a–a, b–b | — | +.001 / +.001 (.920 / .732) | — | ≈ |
| `densex5l` seed pair, poses averaged | Both `densex5l` seeds | — | +.001 / −.001 (.920 / .731) | — | ≈ |
| ViT-H + ViT-L, averaged | `densesymx5h` + `densesymx5l`, pairs a–a, b–b | — | +.001 / +.001 (.920 / .732) | — | ≈ tie with the winner; a ViT-H costs more than a ViT-L |
| 4 models, ViT-H + ViT-L, averaged | 2 seeds of `densesymx5h` + 2 of `densesymx5l` | — | +.000 / +.001 (.919 / .733) | — | ❌ val below the winner |
| No add-on (reference) | One `densesymx5l` model | — | ref (.919 / .732) | — | reference |
| ViT-H seed pair, matches pooled | Both `densesymx5h` seeds in one PnP | — | −.000 / +.001 (.919 / .732) | — | ❌ val below the winner |
| ViT-H seed pair, poses averaged | Both `densesymx5h` seeds | — | −.000 / +.001 (.919 / .733) | — | ❌ val below the winner |
| 4 models, ViT-H + ViT-L, pooled | Same four models, matches pooled | — | −.001 / +.002 (.919 / .734) | — | ❌ highest test, but val below the winner |
| Seed pair, matches pooled | Both `densesymx5l` seeds, 2D–3D matches in one PnP | — | −.001 / +.001 (.918 / .733) | — | ≈ (val lower) |
| `densex5l` + `densex5`, pooled | ViT-L + ViT-B without symmetric targets, pairs a–a, b–b | — | −.002 / −.003 (.918 / .728) | — | ❌ |
| `densex5l` + `densex5`, averaged | Pairs a–a, b–b | — | −.002 / −.005 (.917 / .727) | — | ❌ |
| ViT-H + ViT-L, pooled | `densesymx5h` + `densesymx5l`, pairs a–a, b–b | — | −.002 / −.000 (.917 / .731) | — | ❌ |
| 4 symmetric-target models, averaged | 2 seeds of `densesymx5l` + 2 of `densesymx5` | — | −.003 / −.005 (.917 / .727) | — | ❌ |
| `densesymx5l` + `densesymx5`, averaged | Pairs a–a, b–b | — | −.003 / −.006 (.916 / .725) | — | ❌ |
| 4 symmetric-target models, pooled | Same four models, matches pooled | — | −.007 / −.008 (.912 / .724) | — | ❌ |
| `densesymx5l` + `densesymx5`, pooled | Pairs a–a, b–b | — | −.008 / −.009 (.911 / .723) | — | ❌ |

**On direct-regression poses**

> 🏆 **Winner here:** default detections. No refiner is used: refiners help direct-regression poses, not PnP poses.

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🥇 **`cnxs`** | Own render-and-compare refiner (ConvNeXt-B, trained on DR-like small errors, lr 5e-5), 1 iteration, on `tlwocc` x4 seed-a poses | — | +.018 / +.029 (.905 / .698) | — | ✅ on DR poses; not used: no gain on PnP poses |
| `cnxa` | Same refiner, default (broader) noise mix | — | +.011 / +.028 (.899 / .697) | — | ✅ (< `cnxs`) |
| Ensemble | Pose average of the 2 seed models `tok4x` + `tok4x2` (ref: seed mean) | — | n/a / +.003 (n/a / .669) | — | ≈ (val TBD) |
| `cnxb` | As `cnxa`, lr 1e-4 | — | +.002 / +.001 (.889 / .670) | — | ❌ |
| 🏆 **No add-on (reference)** | Direct-regression poses, default detections | — | ref | — | default detections, no refiner |
| Own detector | LW-DETR-small detections instead of the default ones (`tok4x` seed-a poses) | — | n/a / −.014 (n/a / .655) | — | ❌ |
| CosyPose | Public CosyPose PBR refiner, 1 iteration, on `tlwocc` x4 seed-a poses | — | n/a / −.053 (n/a / .616) | — | ❌ |


### Didn't help (for now):
#### A. Box jitter (`--bbox_crop_percent`, default 10 %) — ref: previous recipe at 10 %, x2

> 🏆 **Winner here:** 10 % box jitter.

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🏆 **`symtok2x` / `base`** | 10 % (default) | ref (.873 / .653) | — | — | kept (all later runs) |
| `bbox15` | 15 % | −.003 / −.000 (.871 / .653) | — | — | ≈ |
| `densex5j15` | 15 % on `densex5` + PnP (jitter was only screened for direct regression), ref `densex5` x2 | −.003 / −.001 (.909 / .716) | TBD | TBD | Low priority, do on x2 only. ❌ 10 % stays |
| `bbox20` | 20 % | −.010 / −.003 (.863 / .650) | — | — | ❌ |
| `bbox5` | 5 % | −.015 / −.003 (.858 / .650) | — | — | ❌ |
| `bbox30` | 30 % | −.023 / −.009 (.850 / .644) | — | — | ❌ |
| `bbox0` | 0 % (no jitter) | −.122 / −.029 (.751 / .625) | — | — | ❌ |

Val adds ±10 % box noise (= the default training jitter), so it favours 10 %; judge jitter on test: 5–20 % are all within .003.


### Different Leaderboard
#### A. Training data (PBR + real = separate leaderboard category) — ref: `tlwocc`

> 🥇 **Best of the PBR + real category** (not part of the PBR-only winner): `densesymx5lreal` (.767, one seed); with two seeds `densex5real` (.753).

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🥇 **`densesymx5lreal`** | **The LM-O winner with real images**: ViT-L/512, symmetric targets, PBR + real (25 % real), seed a (`lmo-m18x4-densesymx5lreal-002`; compare on test only, val is inflated). Test +.036 over the PBR-only winner (.732), +.014 over `densex5real` x2 | — | n/a / +.036 vs the PBR-only winner (.993 / **.767**) | — | highest PBR + real test so far; one seed, no adoption decision |
| 🥇 **`densex5real`** | `densex5` + the same real LM images (ref `real2x`; compare on test only, val is inflated). Against PBR-only `densex5`: test +.036 | +.015 / +.072 (.986 / .753) | TBD | TBD | ✅ best PBR + real with 2 seeds |
| `real2x` | PBR + real LM images (LM `test_all` minus BOP19 images, 25 % real); val inflated (real val views ~5° from training views) | +.089 / +.020 (.972 / .681) | TBD | — | ✅ (PBR + real) |

#### B. RGB-D (separate leaderboard category)

> 🥇 **Separate RGB-D category** (not part of the winner).

| Config | Change | x2 | x4 | x8 | Verdict |
|---|---|---|---|---|---|
| 🥇 **`densesymx5l` seed pair + depth** | The winner's averaged seed pair (RGB .7323), PBR only | — | n/a / +.108 (n/a / .776) | — | separate category · best |
| `densesymx5l` + depth | One model (RGB .732), mean of 2 seeds, PBR only | — | n/a / +.107 (n/a / .775) | — | separate category: +.044 from depth |
| `densesymx5lreal` + depth | ViT-L/512 dense, **PBR + real**, seed a (RGB .767), ref `tlwocc` x4 | — | n/a / +.109 (n/a / .776) | — | separate category: +.009 from depth; level with the PBR-only seed pair |
| `densex5real` + depth | ViT-B/384 dense, **PBR + real**, mean of 2 seeds (RGB .753), ref `tlwocc` x2 | n/a / +.113 (n/a / .774) | — | — | separate category: +.021 from depth |
| `tok4x` + depth (old) | Direct regression, mean of 2 seeds (RGB .666), ref `tok4x` | — | n/a / +.084 (n/a / .751) | — | superseded |

**Depth correction on the three datasets** (official BOP19 AR, default detections, evaluation only, `$NAS_HOME/results/m18_rgbd/`, 2026-12-04). Only the distance along the line of sight changes; 3.4 to 5.3 ms per image.

| Dataset | RGB model | Training data | RGB | RGB-D | VSD / MSSD / MSPD (RGB-D) | Older RGB-D (direct regression, PBR only) |
|---|---|---|---|---|---|---|
| LM-O | `densesymx5l` (ViT-L, x4), 2 seeds | PBR only | .732 | **.775** | .622 / .811 / .893 | .751 |
| LM-O | `densesymx5lreal` (ViT-L, x4), 1 seed (2026-12-08) | PBR + real | .767 | .776 | .624 / .812 / .894 | — |
| LM-O | `densex5real` (ViT-B, x2), 2 seeds | PBR + real | .753 | .774 | .625 / .808 / .889 | — |
| YCB-V | `densesymx5real` (ViT-B, x2), 1 seed | PBR + real | .830 | .874 | .824 / .914 / .883 | .850 |
| T-LESS | `densesymx5real` (ViT-B, x2), 1 seed | PBR + real | .814 | .856 | .790 / .849 / .928 | .859 |
| T-LESS | `densesymx5` (ViT-B, x4), 1 seed | PBR only | .843 | **.868** | .802 / .860 / .941 | .859 |

- The dense poses gain less from depth (+.009 to +.044) than the old direct-regression poses did (+.08 to +.15): their distances are already better.
- On LM-O the real training images add +.036 in RGB but nothing once depth is used (ViT-L: .776 with and without them; one seed with real images).
- On T-LESS the PBR-only x4 model reaches .868 with depth, +.009 over the older PBR-only RGB-D score (.859) although its RGB start is .08 higher (.843 against .762). The real-image model (x2) ends at .856.
