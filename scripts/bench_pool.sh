#!/usr/bin/env bash
# Speed test of one node pool (2026-12-02): the dense ViT-L/512 training of the LM-O winner for a few
# hundred iterations, as the real runs (scripts/m18_dense.sh densesymx5l), no evaluation. Prints the
# machine (GPUs, CPUs) first; read the it/s of the last progress bars in the job log afterwards
# (the first iterations include compilation). Compare with the A100-80GB reference: 2 GPUs,
# global batch 32, 3.45 it/s (lmo-m18x4-densex5l-001).
#
# Usage (repo root), the pool and size are the job's (rcp/project.env):
#   NODE_POOL=a100-40g GPUS=2 CPUS=16 MEMORY=96Gi bash rcp/train.sh lmo-m20-bench-a40-001 bash scripts/bench_pool.sh
set -euo pipefail
: "${RUN_DIR:?run inside a train job (RUN_DIR not set)}"
echo "== host $(hostname), $(nproc) CPUs"; nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c
EPOCHS=1 SPE=${SPE:-12800} MODES=" " bash scripts/m18_dense.sh densesymx5l
echo "== bench done ($(date '+%F %T'))"
