#!/usr/bin/env bash
# Baselines for the untrained Qwen3.5-4B on HiddenBench, seeds 0-3:
#   full_info  independent agents, each given every fact (the single informed agent)
#   pool       independent agents, each with its own share of the private facts, no communication
#   ff         debate, two rounds, with word-for-word fact forwarding
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
SERVED=qwen3.5-4b
export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"
scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
scripts/launch/serve.sh start $SERVED --gpus 0 || { echo "SERVER FAILED"; tail -n 40 "$RCI_LOGS"/serve/${SERVED}_*.log; exit 1; }
export RCI_BASE_URLS=$(cat "$RCI_RESULTS/.urls/$SERVED.txt")
trap 'scripts/launch/serve.sh stop $SERVED' EXIT
OUT=$RCI_RESULTS/ladder/$SERVED
run_cell() {  # name, protocol, protocol kwargs, task kwargs
  local t0=$(date +%s)
  python -m rci.run --task hiddenbench --task-kwargs "$4" --protocol "$2" --protocol-kwargs "$3" \
    --n-agents 4 --seeds 0,1,2,3 --base-urls "$RCI_BASE_URLS" --model $SERVED --out "$OUT/$1" \
    --max-actions 16 --max-steps 24 --concurrency ${CONC:-16} --save-transcripts ${EXTRA:-} \
    > "$RCI_LOGS/ladder_q4_$1.log" 2>&1
  echo "cell $1: exit $? in $(( $(date +%s) - t0 )) s"
  tail -n 2 "$RCI_LOGS/ladder_q4_$1.log" | cut -c1-300
}
run_cell full_info independent '{}' '{"profile": "full", "confidence": true}'
run_cell pool independent '{}' '{"profile": "hidden", "confidence": true}'
run_cell ff debate '{"rounds": 2, "forward_facts": true}' '{"profile": "hidden", "confidence": true, "hint": true}'
du -sh "$OUT"
