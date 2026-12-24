#!/usr/bin/env bash
# Smoke comparison of the two heads options (inside a train job; RUN_DIR set).
#   OPTION=nohead : PnP only (--no_regression_head), plain XYZ targets
#   OPTION=symboth: both heads, symmetric XYZ targets (--dense_symmetric_xyz, as densesym)
# One epoch of SPE samples (default the real first epoch: 84416), then PnP evaluation on
# noisy-box validation (val_real, box noise 0.1) and the dr pose for symboth.
set -euo pipefail
: "${RUN_DIR:?run inside a train job}"
OPTION=${OPTION:?set OPTION=nohead or symboth}
SPE=${SPE:-84416}
VAL=${VAL:-2000}
PY=(.venv/bin/python)
case "$OPTION" in
    nohead) HEADS=(--no_regression_head); MODES=(pnp) ;;
    symboth) HEADS=(--dense_symmetric_xyz); MODES=(pnp dr) ;;
    *) echo "unknown OPTION $OPTION"; exit 5 ;;
esac
"${PY[@]}" src/train.py --dataset LMO --bop_val_split val --max_val_samples "$VAL" \
    --rotation_format matrix --rotation_loss 6d_relative_frobenius --max_lr 1e-4 --min_lr 1e-6 \
    --epochs "${EPOCHS:-1}" --num_hidden_layers 0 --hidden_layer_dim 0 --nb_class_tokens 1 --batch_size 32 \
    --vit_model vit_b_16_384 --optimizer muon --scheduler cosineannealingwarmrestarts \
    --num_workers 8 --merge_outputs --no_mlp --bbox_crop_percent 10 --depth_mode site \
    --translation_loss relative_translation --log_dir "$RUN_DIR/" \
    --model_save_path "$RUN_DIR/model.pth" --resume auto --object_conditioning token \
    --symmetric_rotation_loss --bop_pixel_aug domain_gap --bop_occlusion_aug \
    --translation_loss_weight 2 \
    --dense_heads --dense_size 64 --mask_loss_weight 1 --xyz_loss_weight 1 \
    --bop_epoch_samples "$SPE" --bop_sampler_seed 0 --selection_metric val_loss \
    "${HEADS[@]}"
for mode in "${MODES[@]}"; do
    "${PY[@]}" src/bop_evaluate.py --dataset lmo --model_weights "$RUN_DIR/last.pt" \
        --vit_model vit_b_16_384 --depth_mode site --object_conditioning token --dense_heads \
        --dense_size 64 $( [[ $OPTION == nohead ]] && echo --no_regression_head ) \
        --pose_mode "$mode" --splits val_real --box_noise 0.1 \
        --out_dir "$RUN_DIR/eval_smoke_$mode"
    .venv/bin/python scripts/val_score.py "$RUN_DIR/eval_smoke_$mode" \
        > "$RUN_DIR/eval_smoke_$mode/val_score.txt"
done
echo "SMOKE OK"
