#!/usr/bin/env bash
# M18 multi-head network: the tlwocc recipe (token conditioning, symmetric rotation loss,
# 384 px, ViT-B) + dense heads (visible mask + object coordinates, src/models.py DenseHead), then
# the four pose modes of src/pnp.py evaluated on the same weights, as scripts/m10_ablations.sh:
# validation (GT boxes and noisy boxes) first, the LM-O test with the BOP default detections and
# the official BOP19 eval (last.pt). DONE files per step, so a restarted job continues.
#
# Usage (from the project root, inside a job), one variant per job; a trailing "2" = seed 1:
#   CPUS=16 bash rcp/train.sh lmo-m18-dense-001 bash -c 'SPE=$((2 * 42208)) bash scripts/m18_dense.sh dense'
# DATASET=lmo (default) | ycbv | tless (2026-11-28). SPE defaults to the 2x budget of the dataset
# (LM-O 84,416; YCB-V 221,592; T-LESS 316,560 samples per epoch; 4x is twice that). YCB-V and
# T-LESS have no real validation here: validation uses val_pbr. Their evaluation is slow, so by
# default they skip the GT-box validation (user, 2026-11-28; GT_VAL=1 to add it): every pose mode
# still gets the noisy-box validation and the test.
#   CPUS=16 bash rcp/train.sh ycbv-m18-densex5-001 bash -c 'DATASET=ycbv bash scripts/m18_dense.sh densex5'
# Variants (loss weights are untuned, TASKS.md M18.6 (c): run them in parallel, with seeds):
#   dense     mask BCE weight 1, XYZ L1 weight 1
#   densex5   XYZ L1 weight 5  (the XYZ term is small next to the pose losses)
#   densexl   XYZ L1 weight 0.2
#   densex2w  XYZ L1 weight 2 (2026-12-13)
#   densesym  as dense, with the XYZ target of the symmetric pose the rotation loss picks
#             (--dense_symmetric_xyz, M18.6a; eggbox / glue on LM-O)
#   densesymx5  symmetric XYZ targets and XYZ L1 weight 5 (both adopted 2026-11-21)
#   densesymx5l densesymx5 with ViT-L/16 at 512 px (2 GPUs: GPUS=2 CPUS=16 MEMORY=96Gi; SPE as wanted, e.g. 4x)
#   densex5l    densex5 (no symmetric XYZ targets) with ViT-L/16 at 512 px (2 GPUs, as densesymx5l; 2026-11-24)
#   densesymx5h densesymx5 with ViT-H/14 at 518 px (4 GPUs: GPUS=4 CPUS=44 MEMORY=192Gi, NUM_WORKERS=11;
#               2026-11-27)
# M18.7 (2026-11-25), each one change from densex5:
#   densex10     XYZ L1 weight 10
#   densex5m05 / densex5m20 / densex5m50   mask BCE weight 0.5 / 2 / 5
#   densex5r05 / densex5r20                rotation loss weight 0.5 / 2
#   densex5t1 / densex5t5                  translation loss weight 1 / 5 (reference 2; 2026-12-13)
# 2026-12-16 (presentation: Exp 2 and the XYZ sweep at translation weight 1, T weight 2 only in Exp 3):
#   densex1t1 / densex2t1 / densex10t1 / densexlt1   XYZ L1 weight 1 / 2 / 10 / 0.2, translation weight 1
#               (XYZ 5 with weight 1 is densex5t1)
#   densex5r0 / densex5t0 / densex5rt0   rotation / translation / both regression losses off (weight 0), from densex5
#               (XYZ 5, T 2): the pose comes from PnP only; the regression head is untrained in the last (2026-12-18)
#   densesymx5c1 / densesymx5c5 / densesymx5c25 / densesymx5c100   densesymx5 + reprojection consistency between the regression
#               pose and the XYZ map (--consistency_loss_weight 1 / 5 / 25 / 100, src/engine.py M18.8; 2026-12-18)
#   densex1rt0   PnP head only as Exp 2: mask / XYZ weights 1, regression losses 0 (2 seeds, 2026-12-20; the
#               both-heads pair is densex1t1 / densex1t12)
#   densex15 / densex15rt0   XYZ weight 15, T 2: both heads / PnP head only (regression losses 0) (2026-12-20)
#   densex15t1 / densex20t1 / densex30t1 / densex50t1   XYZ L1 weight 15 / 20 / 30 / 50, translation weight 1 (2026-12-17)
#   nhs1 / nhs1l  no regression head, mask / XYZ weights 1, symmetric XYZ targets picked from the predicted
#               map (--dense_symmetry_choice xyz), ViT-B/384 / ViT-L/512 (Exp 4, 2026-12-24)
#   densex5noaug  no pixel augmentation; rectangles and T weight 2 kept (2026-12-13)
#   densex5j15   box jitter 15 % (default 10 %)
#   densex5op8   occlusion rectangles with p 0.8 (default 0.5)
#   densex5obig  up to 6 rectangles of up to 40 % of the side (default 4, 30 %)
#   densex5ocut  also pasted pixels of another object, p 0.5 (removed from the dense targets)
#   densex5real  PBR + real LM images, 25 % real per object (as scripts/m17_real.sh): PBR + real
#                category; baseline lmo-m17-real2x{,2}; its real validation is biased
#   densex5ochide  the dense targets follow the occlusion rectangles: removed from mask and XYZ
#   densex5ocmask  removed from the mask only (XYZ still supervised under the rectangles)
#   densex5nosymrot  rotation loss without the minimum over object symmetries (2026-11-27: on the
#               direct-regression M4/M5 runs the symmetric loss scored lower on validation)
#   densex5both  per-object heads AND the object class token (--object_conditioning both, as the M4
#               both2x run): the pose and the dense outputs are then per object (2026-11-27)
#   densex5d128  mask and XYZ maps of side 128 instead of 64 (--dense_size; 2026-11-28)
#   densesymx5real / densesymx5lreal  the LM-O winner's targets (symmetric XYZ, weight 5) with PBR + real
#               images, 25 % real per object (train_mix; T-LESS also --bop_real_background), ViT-B/384 /
#               ViT-L/512 (user, 2026-12-02: PBR + real everywhere). Compare on test only (real val is biased).
# Baseline for the DR head: tlwocc / tlwocc2 (same SPE); for the pose modes: DR of the same run.
# Compare per pose mode with `scripts/val_score.py` on eval_val_<mode>, eval_valn_<mode>.
set -euo pipefail
: "${RUN_DIR:?run inside a train job (RUN_DIR not set)}"
export PYTHONPATH=.
EPOCHS=${EPOCHS:-150}
DATASET=${DATASET:-lmo}
case $DATASET in
    lmo)   TRAIN_DS=LMO   X2=$((2 * 42208)); vals=(val_real val_pbr) noisy=val_real gt_val=1 ;;
    ycbv)  TRAIN_DS=YCBV  X2=221592;         vals=(val_pbr) noisy=val_pbr gt_val=0 ;;
    tless) TRAIN_DS=TLESS X2=316560;         vals=(val_pbr) noisy=val_pbr gt_val=0 ;;
    *) echo "unknown dataset $DATASET"; exit 5 ;;
esac
SPE=${SPE:-$X2}
GT_VAL=${GT_VAL:-$gt_val}
DET=$(ls "$NAS_HOME"/datasets/bop_detections/default_task1/bop23_default_detections_for_task1/gdrnppdet-pbr/gdrnppdet-pbr_"$DATASET"-test_*.json)
CSV=fastposevitmo_$DATASET-test.csv
MODES=${MODES:-"dr pnp pnp_init dr_rot_pnp_t"}

(( $# == 1 )) || { echo "usage: $0 VARIANT[2]"; exit 5; }
VARIANTS=" dense densex5 densexl densesym densesymx5 densesymx5l densesymx5h densex5l densex10 densex5m05
densex5m20 densex5m50 densex5r05 densex5r20 densex5j15 densex5op8 densex5obig densex5ocut
densex5real densex5ochide densex5ocmask densex5nosymrot densex5both densex5d128 densesymx5real densesymx5lreal
densex5t1 densex5t5 densex2w nhs1 nhs1l nhx1l nhx05 nhx1 nhx5 nhx15 nhx30 nhm025 nhm05 nhm2w nhm5 densex5noaug densex1t1 densex2t1 densex10t1 densexlt1 densex15t1 densex20t1 densex30t1 densex50t1 densex5r0 densex5t0 densex5rt0 densesymx5c1 densesymx5c5 densesymx5c25 densesymx5c100 densex15 densex15rt0 densex1rt0 "
VARIANTS=" $(echo $VARIANTS) "
v=$1 base=$1 seed=0
if [[ $VARIANTS != *" $v "* && $v == *2 ]]; then
    base=${v%2} seed=1
fi
VIT=vit_b_16_384 DEPTH=site COND=token
MASK_W=1 XYZ_W=1 DENSE=${DENSE:-64} extra=()  # DENSE=128 to override
case $base in
    dense)   ;;
    densex5) XYZ_W=5 ;;
    densexl) XYZ_W=0.2 ;;
    densex2w) XYZ_W=2 ;;
    densesym) extra=(--dense_symmetric_xyz) ;;
    densesymx5) XYZ_W=5; extra=(--dense_symmetric_xyz) ;;
    densesymx5l) XYZ_W=5; VIT=vit_l_16_512; extra=(--dense_symmetric_xyz) ;;
    densesymx5h) XYZ_W=5; VIT=vit_h_14_518; extra=(--dense_symmetric_xyz) ;;
    densex5l) XYZ_W=5; VIT=vit_l_16_512 ;;
    densex10) XYZ_W=10 ;;
    densex5m05) XYZ_W=5 MASK_W=0.5 ;;
    densex5m20) XYZ_W=5 MASK_W=2 ;;
    densex5m50) XYZ_W=5 MASK_W=5 ;;
    densex5r05) XYZ_W=5; extra=(--rotation_loss_weight 0.5) ;;
    densex5r20) XYZ_W=5; extra=(--rotation_loss_weight 2) ;;
    densex5t1) XYZ_W=5; extra=(--translation_loss_weight 1) ;;
    densex5t5) XYZ_W=5; extra=(--translation_loss_weight 5) ;;
    densex1t1) XYZ_W=1; extra=(--translation_loss_weight 1) ;;
    densex2t1) XYZ_W=2; extra=(--translation_loss_weight 1) ;;
    densex10t1) XYZ_W=10; extra=(--translation_loss_weight 1) ;;
    densexlt1) XYZ_W=0.2; extra=(--translation_loss_weight 1) ;;
    densex5r0) XYZ_W=5; extra=(--rotation_loss_weight 0) ;;
    densex5t0) XYZ_W=5; extra=(--translation_loss_weight 0) ;;
    densex5rt0) XYZ_W=5; extra=(--rotation_loss_weight 0 --translation_loss_weight 0) ;;
    densesymx5c1) XYZ_W=5; extra=(--dense_symmetric_xyz --consistency_loss_weight 1) ;;
    densesymx5c5) XYZ_W=5; extra=(--dense_symmetric_xyz --consistency_loss_weight 5) ;;
    densesymx5c25) XYZ_W=5; extra=(--dense_symmetric_xyz --consistency_loss_weight 25) ;;
    densesymx5c100) XYZ_W=5; extra=(--dense_symmetric_xyz --consistency_loss_weight 100) ;;
    densex1rt0) XYZ_W=1; extra=(--rotation_loss_weight 0 --translation_loss_weight 0) ;;
    nhx05) XYZ_W=0.5; extra=(--no_regression_head --selection_metric val_loss) ;;  # M18.9 PnP head only
    nhx1) XYZ_W=1; extra=(--no_regression_head --selection_metric val_loss) ;;
    nhx5) XYZ_W=5; extra=(--no_regression_head --selection_metric val_loss) ;;
    nhx15) XYZ_W=15; extra=(--no_regression_head --selection_metric val_loss) ;;
    nhx30) XYZ_W=30; extra=(--no_regression_head --selection_metric val_loss) ;;
    nhx1l) VIT=vit_l_16_512; extra=(--no_regression_head --selection_metric val_loss) ;;  # nhx1 with ViT-L/512
    # M18.10 PnP head only, symmetric XYZ targets picked from the predicted map; nhs1l = ViT-L/512
    nhs1) extra=(--no_regression_head --selection_metric val_loss --dense_symmetric_xyz --dense_symmetry_choice xyz) ;;
    nhs1l) VIT=vit_l_16_512
           extra=(--no_regression_head --selection_metric val_loss --dense_symmetric_xyz --dense_symmetry_choice xyz) ;;
    nhm025) XYZ_W=1; MASK_W=0.25; extra=(--no_regression_head --selection_metric val_loss) ;;  # M18.9 mask-weight sweep
    nhm05) XYZ_W=1; MASK_W=0.5; extra=(--no_regression_head --selection_metric val_loss) ;;
    nhm2w) XYZ_W=1; MASK_W=2; extra=(--no_regression_head --selection_metric val_loss) ;;
    nhm5) XYZ_W=1; MASK_W=5; extra=(--no_regression_head --selection_metric val_loss) ;;
    densex15) XYZ_W=15 ;;
    densex15rt0) XYZ_W=15; extra=(--rotation_loss_weight 0 --translation_loss_weight 0) ;;
    densex15t1) XYZ_W=15; extra=(--translation_loss_weight 1) ;;
    densex20t1) XYZ_W=20; extra=(--translation_loss_weight 1) ;;
    densex30t1) XYZ_W=30; extra=(--translation_loss_weight 1) ;;
    densex50t1) XYZ_W=50; extra=(--translation_loss_weight 1) ;;
    densex5noaug) XYZ_W=5; extra=(--no_pixel_augmentation) ;;
    densex5j15) XYZ_W=5; extra=(--bbox_crop_percent 15) ;;
    densex5op8) XYZ_W=5; extra=(--bop_occlusion_p 0.8) ;;
    densex5obig) XYZ_W=5; extra=(--bop_occlusion_max_holes 6 --bop_occlusion_max_size 0.4) ;;
    densex5ocut) XYZ_W=5; extra=(--bop_cutout_p 0.5) ;;
    densex5real) XYZ_W=5; extra=(--bop_train_split train_mix --bop_real_fraction 0.25) ;;
    densex5ochide) XYZ_W=5; extra=(--bop_occlusion_targets hide) ;;
    densex5ocmask) XYZ_W=5; extra=(--bop_occlusion_targets hide_mask) ;;
    densex5nosymrot) XYZ_W=5; extra=(--no-symmetric_rotation_loss) ;;
    densex5both) XYZ_W=5 COND=both ;;
    densex5d128) XYZ_W=5 DENSE=128 ;;
    densesymx5real) XYZ_W=5; extra=(--dense_symmetric_xyz --bop_train_split train_mix --bop_real_fraction 0.25) ;;
    densesymx5lreal) XYZ_W=5; VIT=vit_l_16_512
                     extra=(--dense_symmetric_xyz --bop_train_split train_mix --bop_real_fraction 0.25) ;;
    *) echo "unknown variant $v"; exit 5 ;;
esac
# T-LESS real images have a black background (scripts/m17_real.sh).
[[ $DATASET == tless && " ${extra[*]} " == *" train_mix "* ]] && extra+=(--bop_real_background)
out=$RUN_DIR/$v
mkdir -p "$out"
NGPU=$(nvidia-smi -L | wc -l)
PY=(.venv/bin/python)
(( NGPU > 1 )) && PY=(.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node="$NGPU")
if [[ ! -e $out/TRAINED ]]; then
    echo "== $v: train, seed $seed, $NGPU GPU(s) ($(date '+%F %T'))"
    "${PY[@]}" src/train.py --dataset "$TRAIN_DS" --bop_val_split val \
        --max_val_samples 2000 --rotation_format matrix --rotation_loss 6d_relative_frobenius \
        --max_lr 1e-4 --min_lr 1e-6 --epochs "$EPOCHS" --num_hidden_layers 0 --hidden_layer_dim 0 \
        --nb_class_tokens 1 --batch_size 32 --vit_model "$VIT" --optimizer muon \
        --scheduler cosineannealingwarmrestarts --num_workers "${NUM_WORKERS:-14}" --merge_outputs --no_mlp \
        --bbox_crop_percent 10 --depth_mode "$DEPTH" --translation_loss relative_translation \
        --log_dir "$out/" --model_save_path "$out/model.pth" --resume auto \
        --checkpoint_minutes "${CHECKPOINT_MINUTES:-10}" \
        --object_conditioning "$COND" --symmetric_rotation_loss --bop_pixel_aug domain_gap \
        --translation_loss_weight 2 --bop_occlusion_aug \
        --dense_heads --dense_size "$DENSE" --mask_loss_weight "$MASK_W" --xyz_loss_weight "$XYZ_W" \
        --bop_epoch_samples "$SPE" --bop_sampler_seed "$seed" "${extra[@]}"
    touch "$out/TRAINED"
fi
NOHEAD=()
if [[ $base == nh[xms]* ]]; then  # M18.9: no regression head, so only the PnP pose exists
    [[ -z ${MODES// } ]] || MODES=pnp  # blank = no evaluation (tests, smoke runs)
    NOHEAD=(--no_regression_head)
fi
EVAL=(.venv/bin/python src/bop_evaluate.py --dataset "$DATASET" --model_weights "$out/last.pt"
      --vit_model "$VIT" --depth_mode "$DEPTH" --object_conditioning "$COND" --dense_heads
      --dense_size "$DENSE" ${NOHEAD[@]+"${NOHEAD[@]}"})
for mode in $MODES; do
    if (( GT_VAL )) && [[ ! -e $out/eval_val_$mode/DONE ]]; then
        echo "== $v: eval validation, GT boxes, $mode ($(date '+%F %T'))"
        "${EVAL[@]}" --splits "${vals[@]}" --pose_mode "$mode" --out_dir "$out/eval_val_$mode"
        .venv/bin/python scripts/val_score.py "$out/eval_val_$mode" > "$out/eval_val_$mode/val_score.txt"
        touch "$out/eval_val_$mode/DONE"
    fi
    if [[ ! -e $out/eval_valn_$mode/DONE ]]; then  # noisy boxes: see scripts/m12_valeval.sh
        "${EVAL[@]}" --splits "$noisy" --pose_mode "$mode" --box_noise 0.1 --out_dir "$out/eval_valn_$mode"
        .venv/bin/python scripts/val_score.py "$out/eval_valn_$mode" > "$out/eval_valn_$mode/val_score.txt"
        touch "$out/eval_valn_$mode/DONE"
    fi
done
for mode in $MODES; do
    if [[ ! -e $out/eval_det_$mode/DONE ]]; then
        echo "== $v: eval $DATASET test, detections, $mode ($(date '+%F %T'))"
        "${EVAL[@]}" --splits test --pose_mode "$mode" --detections "$DET" --out_dir "$out/eval_det_$mode"
        bash scripts/bop_eval.sh "$out/eval_det_$mode" "$CSV" \
            > "$out/eval_det_$mode/bop_eval_test.log" 2>&1
        touch "$out/eval_det_$mode/DONE"
    fi
done
echo "== $v: all done ($(date '+%F %T'))"
