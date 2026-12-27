#!/usr/bin/env bash
# Stop running experiment scripts, the trainer and the model servers listed in results/.urls, freeing the GPU.
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
pkill -f "setup/([0-9][0-9]_[a-z0-9_]+|train_lora|eval_free3)\.sh" 2>/dev/null
pkill -f "rci\.(run|tasks|recursion)" 2>/dev/null
pkill -f "training/train_lora.py" 2>/dev/null
cd "$RCI_REPO" && for f in "$RCI_RESULTS"/.urls/*.txt; do
  [ -e "$f" ] && scripts/launch/serve.sh stop "$(basename "$f" .txt)" 2>&1 | tail -n 1
done
sleep 3
nvidia-smi --query-gpu=memory.used --format=csv,noheader
