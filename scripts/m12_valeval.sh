#!/usr/bin/env bash
# Audit W2 (TASKS.md): validation evaluation (LM real val + PBR val, GT boxes, own recalls) of
# finished LM-O pose models, so that configurations are chosen on validation, not on LM-O test.
# Takes variant folders (RUN/<variant>, holding last.pt); the evaluation flags follow the variant
# name as in scripts/m10_ablations.sh (a trailing 2 = second seed). Output: <variant>/eval_val/
# (summary.json, table_<split>.md, val_score.txt; DONE file, so it can be restarted) and
# <variant>/eval_valn/ (the same on LM real val with the boxes perturbed by up to 10 % per side).
#
# Usage (repo root, dev or a job with a GPU):
#   bash scripts/m12_valeval.sh $NAS_HOME/outputs/FastPose-ViT/runs/lmo-m10-absrot-001/absrot ...
set -euo pipefail
export PYTHONPATH=.
(( $# )) || { sed -n '9,10p' "$0"; exit 5; }
for dir in "$@"; do
    v=$(basename "$dir"); base=${v%2}
    VIT=vit_b_16_384 DEPTH=site COND=token eval_extra=()
    case $base in
        absrot)  eval_extra=(--no_rotation_compensation) ;;
        scratch) VIT=vit_b_16_384_no_weights ;;
        legacy)  DEPTH=legacy ;;
        ctx)     eval_extra=(--crop_context) ;;
        ctx125)  eval_extra=(--crop_context --crop_scale 1.25) ;;
        ctx15)   eval_extra=(--crop_context --crop_scale 1.5) ;;
        both2x)  COND=both ;;  # M4: per-object heads + class token (scripts/m4_multi.sh)
    esac
    out=$dir/eval_val
    [[ -e $dir/last.pt ]] || { echo "== $v: no last.pt, skipped"; continue; }
    if [[ ! -e $out/DONE ]]; then
        echo "== $v: validation ($(date '+%T'))"
        .venv/bin/python src/bop_evaluate.py --dataset lmo --model_weights "$dir/last.pt" \
            --vit_model "$VIT" --splits val_real val_pbr --depth_mode "$DEPTH" \
            --object_conditioning "$COND" "${eval_extra[@]}" --out_dir "$out" > "$dir/eval_val.log" 2>&1
        .venv/bin/python scripts/val_score.py "$out" > "$out/val_score.txt"
        touch "$out/DONE"
        cat "$out/val_score.txt"
    fi
    # Noisy boxes (audit W2): GT boxes cannot tell models trained with / without box jitter apart
    # (no-jitter models look best on perfect boxes and worst on detections), so validation also
    # runs with the boxes perturbed by up to 10 % per side (fixed seed), LM real val only.
    outn=$dir/eval_valn
    if [[ ! -e $outn/DONE ]]; then
        .venv/bin/python src/bop_evaluate.py --dataset lmo --model_weights "$dir/last.pt" \
            --vit_model "$VIT" --splits val_real --depth_mode "$DEPTH" \
            --object_conditioning "$COND" "${eval_extra[@]}" --box_noise 0.1 --out_dir "$outn" \
            > "$dir/eval_valn.log" 2>&1
        .venv/bin/python scripts/val_score.py "$outn" > "$outn/val_score.txt"
        touch "$outn/DONE"
        cat "$outn/val_score.txt"
    fi
done
