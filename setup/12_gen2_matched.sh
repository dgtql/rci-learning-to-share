#!/usr/bin/env bash
# Generation 2 trained on as many rows as the control: a random subset of generation 2's rows, same parent
# (generation 1) and the same 240 steps. Uses the rows made by 09_gen2.sh and 10_gen2_control.sh.
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
R=$RCI_RESULTS/recursion/standard4/rows
[ -f "$R/control_l0.jsonl" ] && [ -f "$R/G2_l0.jsonl" ] || { echo "rows missing, stopping"; exit 1; }
N=$(wc -l < "$R/control_l0.jsonl")
[ -f "$R/G2m_l0.jsonl" ] || shuf -n "$N" --random-source=<(yes 7) "$R/G2_l0.jsonl" > "$R/G2m_l0.jsonl"
echo "matched rows: $(wc -l < "$R/G2m_l0.jsonl") (control $N)"
[ -d "$RCI_CKPT/qwen3.5-4b-g2m-l0/hf" ] || bash "$RCI_ROOT/setup/train_lora.sh" "$R/G2m_l0.jsonl" "$RCI_CKPT/qwen3.5-4b-g1-l0/hf" \
  qwen3.5-4b-g2m-l0 --steps 240 --lr 1e-4 --rank 16 --seed 0
[ -d "$RCI_CKPT/qwen3.5-4b-g2m-l0/hf" ] || { echo "no matched G2 weights, stopping"; exit 1; }
bash "$RCI_ROOT/setup/eval_free3.sh" qwen3.5-4b-g2m-l0
