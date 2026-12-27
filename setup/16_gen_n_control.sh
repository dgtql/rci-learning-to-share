#!/usr/bin/env bash
# Stale-output control for generation N (N >= 3): same parent (generation N-1) and number of steps as generation N,
# but trained on the lineage's control rows (from 10_gen2_control.sh or 14_lineage_control.sh).
# Usage: 16_gen_n_control.sh LINEAGE SEED N
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
L=$1; SEED=$2; N=$3; P=$((N - 1))
ROWS=$RCI_RESULTS/recursion/standard4/rows/control_$L.jsonl
PARENT="$RCI_CKPT/qwen3.5-4b-g$P-$L/hf"
NAME=qwen3.5-4b-ctrl$N-$L
[ -f "$ROWS" ] && [ -d "$PARENT" ] || { echo "rows or parent missing, stopping"; exit 1; }
echo "control rows: $(wc -l < "$ROWS")"
[ -d "$RCI_CKPT/$NAME/hf" ] || bash "$RCI_ROOT/setup/train_lora.sh" "$ROWS" "$PARENT" $NAME --steps 240 --lr 1e-4 --rank 16 --seed $SEED
[ -d "$RCI_CKPT/$NAME/hf" ] || { echo "no control weights, stopping"; exit 1; }
bash "$RCI_ROOT/setup/eval_free3.sh" $NAME
