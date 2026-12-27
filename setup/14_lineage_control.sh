#!/usr/bin/env bash
# Stale-output control for a further lineage (default l1, seed 1): trains from that lineage's generation 1 on rows
# built from the untrained model's turns. Uses the harvest from 10_gen2_control.sh (seeds 36, 37).
# Usage: 14_lineage_control.sh [LINEAGE] [SEED]
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
L=${1:-l1}; SEED=${2:-1}
SERVED=qwen3.5-4b
LOG=$RCI_LOGS/recursion; mkdir -p "$LOG"
ROWS=$RCI_RESULTS/recursion/standard4/rows/control_$L.jsonl
NAME=qwen3.5-4b-ctrl-$L
if [ ! -f "$ROWS" ]; then
  export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
  scripts/launch/serve.sh start $SERVED --gpus 0 || { echo "SERVER FAILED"; tail -n 30 "$RCI_LOGS"/serve/${SERVED}_*.log | cut -c1-300; exit 1; }
  export RCI_BASE_URLS=$(cat "$RCI_RESULTS/.urls/$SERVED.txt")
  python experiments/recursion.py rows --chain standard4 --gen control --lineage $L > "$LOG/rows_control_$L.cmds"
  i=0
  while IFS= read -r line; do
    i=$((i + 1)); t0=$(date +%s)
    bash -c "$line" > "$LOG/rows_control_${L}_$i.log" 2>&1
    echo "rows control $L step $i: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 4 "$LOG/rows_control_${L}_$i.log" | cut -c1-600
  done < "$LOG/rows_control_$L.cmds"
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
fi
[ -f "$ROWS" ] || { echo "no control rows, stopping"; exit 1; }
echo "control rows: $(wc -l < "$ROWS")"
[ -d "$RCI_CKPT/$NAME/hf" ] || bash "$RCI_ROOT/setup/train_lora.sh" "$ROWS" "$RCI_CKPT/qwen3.5-4b-g1-$L/hf" $NAME --steps 240 --lr 1e-4 --rank 16 --seed $SEED
[ -d "$RCI_CKPT/$NAME/hf" ] || { echo "no control weights, stopping"; exit 1; }
bash "$RCI_ROOT/setup/eval_free3.sh" $NAME
