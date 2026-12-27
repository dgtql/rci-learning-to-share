#!/usr/bin/env bash
# Train generation 1 (LoRA, lineage l0) and evaluate it and the untrained model in free debate.
# 240 steps of 8 rows (about 3 passes over the 637 rows), learning rate 1e-4, rank 16.
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
[ -d "$RCI_CKPT/qwen3.5-4b-g1-l0/hf" ] || bash "$RCI_ROOT/setup/train_lora.sh" "$RCI_RESULTS/recursion/standard4/rows/G1_l0.jsonl" \
  "$RCI_MODELS/Qwen3.5-4B" qwen3.5-4b-g1-l0 --steps 240 --lr 1e-4 --rank 16 --seed 0
[ -d "$RCI_CKPT/qwen3.5-4b-g1-l0/hf" ] || { echo "no G1 weights, stopping"; exit 1; }
bash "$RCI_ROOT/setup/eval_free3.sh" qwen3.5-4b-g1-l0 qwen3.5-4b
