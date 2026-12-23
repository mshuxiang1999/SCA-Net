#!/usr/bin/env bash
set -euo pipefail

python prepare.py --data-root data/f30k_precomp --output-dir artifacts/f30k --warmup-epochs 5

python train.py \
  --data-root data/f30k_precomp \
  --train-artifacts artifacts/f30k/train.npz \
  --val-artifacts artifacts/f30k/dev.npz \
  --warm-checkpoint artifacts/f30k/warm.pt \
  --output-dir runs/f30k \
  --epochs 20 \
  --batch-size 128
