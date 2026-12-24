#!/usr/bin/env bash
# M18.9 smoke test (inside a train job, RUN_DIR set): one epoch of the PnP-only model (no
# regression head) on a small LM-O sample, then the PnP evaluation on 200 validation images.
set -euo pipefail
: "${RUN_DIR:?run inside a train job}"
PY=(.venv/bin/python)
"${PY[@]}" src/train.py --dataset LMO --bop_val_split val --max_val_samples "${VAL:-200}" \
    --rotation_format matrix --rotation_loss 6d_relative_frobenius --max_lr 1e-4 --min_lr 1e-6 \
    --epochs 1 --num_hidden_layers 0 --hidden_layer_dim 0 --nb_class_tokens 1 --batch_size 32 \
    --vit_model vit_b_16_384 --optimizer muon --scheduler cosineannealingwarmrestarts \
    --num_workers 8 --merge_outputs --no_mlp --bbox_crop_percent 10 --depth_mode site \
    --translation_loss relative_translation --log_dir "$RUN_DIR/" \
    --model_save_path "$RUN_DIR/model.pth" --resume auto --object_conditioning token \
    --symmetric_rotation_loss --bop_pixel_aug domain_gap --bop_occlusion_aug \
    --dense_heads --dense_size 64 --mask_loss_weight 1 --xyz_loss_weight 1 \
    --bop_epoch_samples "${SPE:-512}" --bop_sampler_seed 0 --no_regression_head \
    --selection_metric val_loss
"${PY[@]}" src/bop_evaluate.py --dataset lmo --model_weights "$RUN_DIR/last.pt" \
    --vit_model vit_b_16_384 --depth_mode site --object_conditioning token --dense_heads \
    --dense_size 64 --no_regression_head --pose_mode pnp --splits val_real --box_noise 0.1 \
    --out_dir "$RUN_DIR/eval_smoke"
echo "SMOKE OK"
