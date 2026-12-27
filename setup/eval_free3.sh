#!/usr/bin/env bash
# Evaluate served models in free 3-round debate (no forwarding tool) on HiddenBench (65 tasks) and the held-out
# SplitBench tasks (31). Seeds 6-9 by default (override with SEEDS). Called by the generation scripts.
# Usage: eval_free3.sh SERVED_NAME [SERVED_NAME ...]
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"
LOG=$RCI_LOGS/recursion; mkdir -p "$LOG"
for SERVED in "$@"; do
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
  scripts/launch/serve.sh start $SERVED --gpus 0 || { echo "SERVER FAILED $SERVED"; tail -n 30 "$RCI_LOGS"/serve/${SERVED}_*.log | cut -c1-300; continue; }
  URLS=$(cat "$RCI_RESULTS/.urls/$SERVED.txt")
  for SET in hiddenbench splitbench/heldout; do
    TAG=$(echo $SET | tr '/' '_'); t0=$(date +%s)
    python -m rci.run --task hiddenbench \
      --task-kwargs "{\"profile\": \"hidden\", \"confidence\": true, \"hint\": true, \"root\": \"$RCI_DATA/$SET\"}" \
      --protocol debate --protocol-kwargs '{"rounds": 3}' --n-agents 4 --seeds ${SEEDS:-6,7,8,9} --base-urls "$URLS" \
      --model $SERVED --out "$RCI_RESULTS/recursion/standard4/eval/$SERVED/$TAG" --max-actions 16 --max-steps 24 \
      --concurrency ${CONC:-24} --save-transcripts > "$LOG/eval_${SERVED}_$TAG.log" 2>&1
    echo "eval $SERVED $TAG: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 1 "$LOG/eval_${SERVED}_$TAG.log" | cut -c1-300
  done
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
done
