#!/usr/bin/env bash
# Stale-output control for generation 2 (lineage l0): same parent (generation 1) and number of steps as
# generation 2, but trained on rows built from the untrained model's turns (harvest seeds 36, 37).
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
SERVED=qwen3.5-4b
LOG=$RCI_LOGS/recursion; mkdir -p "$LOG"
ROWS=$RCI_RESULTS/recursion/standard4/rows/control_l0.jsonl
if [ ! -f "$ROWS" ]; then
  export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
  scripts/launch/serve.sh start $SERVED --gpus 0 || { echo "SERVER FAILED"; tail -n 30 "$RCI_LOGS"/serve/${SERVED}_*.log | cut -c1-300; exit 1; }
  export RCI_BASE_URLS=$(cat "$RCI_RESULTS/.urls/$SERVED.txt")
  for SET in splitbench splitbench_control; do
    t0=$(date +%s)
    python -m rci.run --task hiddenbench \
      --task-kwargs "{\"profile\": \"hidden\", \"confidence\": true, \"hint\": true, \"root\": \"$RCI_DATA/$SET/train\"}" \
      --protocol debate --protocol-kwargs '{"rounds": 3}' --n-agents 4 --seeds 36,37 --base-urls "$RCI_BASE_URLS" --model $SERVED \
      --out "$RCI_RESULTS/recursion/standard4/harvest/$SERVED/${SET}_train" --max-actions 16 --max-steps 24 \
      --concurrency ${CONC:-24} --save-transcripts --capture > "$LOG/harvest_g0_free3b_$SET.log" 2>&1
    echo "harvest G0 free3 (36,37) $SET: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 1 "$LOG/harvest_g0_free3b_$SET.log" | cut -c1-300
  done
  python experiments/recursion.py rows --chain standard4 --gen control --lineage l0 > "$LOG/rows_control_l0.cmds"
  i=0
  while IFS= read -r line; do
    i=$((i + 1)); t0=$(date +%s)
    bash -c "$line" > "$LOG/rows_control_l0_$i.log" 2>&1
    echo "rows step $i: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 4 "$LOG/rows_control_l0_$i.log" | cut -c1-600
  done < "$LOG/rows_control_l0.cmds"
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
fi
[ -f "$ROWS" ] || { echo "no control rows, stopping"; exit 1; }
[ -d "$RCI_CKPT/qwen3.5-4b-ctrl-l0/hf" ] || bash "$RCI_ROOT/setup/train_lora.sh" "$ROWS" "$RCI_CKPT/qwen3.5-4b-g1-l0/hf" \
  qwen3.5-4b-ctrl-l0 --steps 240 --lr 1e-4 --rank 16 --seed 0
[ -d "$RCI_CKPT/qwen3.5-4b-ctrl-l0/hf" ] || { echo "no control weights, stopping"; exit 1; }
bash "$RCI_ROOT/setup/eval_free3.sh" qwen3.5-4b-ctrl-l0
