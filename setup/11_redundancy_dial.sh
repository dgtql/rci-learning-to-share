#!/usr/bin/env bash
# Redundancy dial: every private fact is given to c of the 4 agents (c = 1 is the standard split, evaluated by
# eval_free3.sh; c = 4 gives every agent every fact). Free 3-round debate on HiddenBench, seeds 6 and 7, c = 2, 3, 4.
# Requires training/redundant_profile.patch applied to RCI-official/.
# Usage: 11_redundancy_dial.sh SERVED_NAME [SERVED_NAME ...]
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"
LOG=$RCI_LOGS/dial; mkdir -p "$LOG"
for SERVED in "$@"; do
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
  scripts/launch/serve.sh start $SERVED --gpus 0 || { echo "SERVER FAILED $SERVED"; tail -n 30 "$RCI_LOGS"/serve/${SERVED}_*.log | cut -c1-300; continue; }
  URLS=$(cat "$RCI_RESULTS/.urls/$SERVED.txt")
  for C in ${COPIES:-2 3 4}; do
    t0=$(date +%s)
    python -m rci.run --task hiddenbench \
      --task-kwargs "{\"profile\": \"redundant\", \"copies\": $C, \"confidence\": true, \"hint\": true, \"root\": \"$RCI_DATA/hiddenbench\"}" \
      --protocol debate --protocol-kwargs '{"rounds": 3}' --n-agents 4 --seeds ${SEEDS:-6,7} --base-urls "$URLS" \
      --model $SERVED --out "$RCI_RESULTS/dial/$SERVED/c$C" --max-actions 16 --max-steps 24 \
      --concurrency ${CONC:-24} --save-transcripts > "$LOG/${SERVED}_c$C.log" 2>&1
    echo "dial $SERVED copies=$C: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 1 "$LOG/${SERVED}_c$C.log" | cut -c1-300
  done
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
done
