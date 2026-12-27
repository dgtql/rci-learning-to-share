#!/usr/bin/env bash
# Generate the training tasks (SplitBench and its companion set) with Qwen3.5-4B as the writer, following
# scripts/data/prepare_splitbench.sh of the official RCI code. Candidates are admitted by how independent agents
# answer them with full, shared and hidden facts, then split into train and heldout.
# Optional: the generated tasks are already in data/, and generating new ones replaces them (set FORCE=1).
# Usage: 06_generate_tasks.sh [N]   (candidates per set, default 200; an existing raw/ set is reused)
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
if [ -f "$RCI_DATA/splitbench/train/benchmark.json" ] && [ -z "${FORCE:-}" ]; then
  echo "data/splitbench already holds generated tasks; set FORCE=1 to generate new ones in their place"; exit 0
fi
cd "$RCI_REPO"
N=${1:-200}
WRITER=qwen3.5-4b
export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"
scripts/launch/serve.sh stop $WRITER > /dev/null 2>&1
scripts/launch/serve.sh start $WRITER --gpus 0 || { echo "SERVER FAILED"; tail -n 40 "$RCI_LOGS"/serve/${WRITER}_*.log; exit 1; }
export RCI_BASE_URLS=$(cat "$RCI_RESULTS/.urls/$WRITER.txt")
trap 'scripts/launch/serve.sh stop $WRITER' EXIT
LOG=$RCI_LOGS/splitbench; mkdir -p "$LOG"
for SET in splitbench splitbench_control; do
  FLAG=""; PROFILES="full shared hidden"
  if [ $SET = splitbench_control ]; then FLAG=--control; PROFILES="full shared"; fi
  RAW=$RCI_DATA/$SET/raw
  t0=$(date +%s)
  [ -f "$RAW/benchmark.json" ] || python -m rci.tasks.splitbench.generate --base-url "$RCI_BASE_URLS" --model $WRITER \
    --n "$N" --out "$RAW" --concurrency 24 $FLAG > "$LOG/${SET}_generate.log" 2>&1
  echo "$SET generate: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 3 "$LOG/${SET}_generate.log" | cut -c1-400
  for P in $PROFILES; do
    t0=$(date +%s)
    python -m rci.run --task hiddenbench --task-kwargs "{\"root\": \"$RAW\", \"profile\": \"$P\", \"confidence\": true}" \
      --protocol independent --n-agents 4 --seeds 0 --base-urls "$RCI_BASE_URLS" --model $WRITER \
      --out "$RCI_RESULTS/splitbench_admission/$SET/$P" --max-actions 16 --max-steps 24 --concurrency 24 \
      > "$LOG/${SET}_admission_$P.log" 2>&1
    echo "$SET admission $P: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 1 "$LOG/${SET}_admission_$P.log" | cut -c1-300
  done
  python -m rci.tasks.splitbench.admit --round "$RAW" --results "$RCI_RESULTS/splitbench_admission/$SET" \
    --out "$RCI_DATA/$SET/admission" $FLAG 2>&1 | tail -n 8 | cut -c1-400
  python -m rci.tasks.splitbench.split split --root "$RCI_DATA/$SET" 2>&1 | tail -n 5 | cut -c1-400
done
du -sh "$RCI_DATA"
