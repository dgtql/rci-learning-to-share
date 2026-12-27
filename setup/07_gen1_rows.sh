#!/usr/bin/env bash
# Training rows for generation 1, lineage l0 (the "standard4" chain of the official RCI code):
#   1. harvest: the untrained model plays the training tasks with fact forwarding (seed 4) and in free 3-round
#      debate (seeds 30, 31), with the first turns captured;
#   2. rows: the official operator turns the turns that pass the protocol check into token rows (no answer labels).
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
SERVED=qwen3.5-4b
export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"
scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
scripts/launch/serve.sh start $SERVED --gpus 0 || { echo "SERVER FAILED"; tail -n 40 "$RCI_LOGS"/serve/${SERVED}_*.log; exit 1; }
export RCI_BASE_URLS=$(cat "$RCI_RESULTS/.urls/$SERVED.txt")
trap 'scripts/launch/serve.sh stop $SERVED' EXIT
LOG=$RCI_LOGS/recursion; mkdir -p "$LOG"
H=$RCI_RESULTS/recursion/standard4/harvest/$SERVED
run() {  # tag, set, protocol kwargs, seeds
  local t0=$(date +%s)
  python -m rci.run --task hiddenbench \
    --task-kwargs "{\"profile\": \"hidden\", \"confidence\": true, \"hint\": true, \"root\": \"$RCI_DATA/$2/train\"}" \
    --protocol debate --protocol-kwargs "$3" --n-agents 4 --seeds $4 --base-urls "$RCI_BASE_URLS" --model $SERVED \
    --out "$H/${2}_train" --max-actions 16 --max-steps 24 --concurrency ${CONC:-24} --save-transcripts --capture \
    > "$LOG/harvest_g0_$1_$2.log" 2>&1
  echo "harvest $1 $2: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 1 "$LOG/harvest_g0_$1_$2.log" | cut -c1-300
}
for SET in splitbench splitbench_control; do
  run forwarding $SET '{"rounds": 2, "forward_facts": true}' 4
  run free3 $SET '{"rounds": 3}' 30,31
done
python experiments/recursion.py rows --chain standard4 --gen G1 --lineage l0 > "$LOG/rows_g1_l0.cmds"
i=0
while IFS= read -r line; do
  i=$((i + 1)); t0=$(date +%s)
  bash -c "$line" > "$LOG/rows_g1_l0_$i.log" 2>&1
  echo "rows step $i: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 6 "$LOG/rows_g1_l0_$i.log" | cut -c1-600
done < "$LOG/rows_g1_l0.cmds"
ls -la "$RCI_RESULTS/recursion/standard4/rows/"
