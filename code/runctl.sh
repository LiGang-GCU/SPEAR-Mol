#!/bin/bash
# Control runs on GPU $1: usage runctl.sh <gpu> <target1> [target2 ...]
PY=/media/jiuzhang/sda/conda/envs/pytorch_env/bin/python
GPU=$1; shift
for D in "$@"; do
  for M in gnn+struct gnn+shuffled; do
    for S in 0 1 2; do
      echo "=== $D $M seed$S gpu$GPU $(date +%H:%M:%S) ==="
      $PY gnn_bond_scorer_v2.py --data $D.jsonl --model $M --seed $S --gpu $GPU
    done
  done
done
echo "CTL_BATCH_DONE gpu$GPU"
