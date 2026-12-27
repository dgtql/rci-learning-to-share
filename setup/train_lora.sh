#!/usr/bin/env bash
# Train one generation with training/train_lora.py in the training environment (called by the generation scripts).
# Usage: train_lora.sh ROWS.jsonl PARENT_DIR SERVED_NAME [train_lora.py options]
# The merged weights are written to checkpoints/SERVED_NAME/hf, where scripts/launch/serve.sh of the official RCI
# code finds them by SERVED_NAME.
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
ROWS=$1; PARENT=$2; NAME=$3; shift 3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=$RCI_REPO
mkdir -p "$RCI_LOGS/lora"
t0=$(date +%s)
/opt/rci-train/bin/python "$RCI_ROOT/training/train_lora.py" --data "$ROWS" --model "$PARENT" --out "$RCI_CKPT/$NAME" "$@" \
  > "$RCI_LOGS/lora/$NAME.log" 2>&1
echo "train exit: $? in $(( $(date +%s) - t0 )) s"
grep -v -E "Warning|warn" "$RCI_LOGS/lora/$NAME.log" | tail -n 14 | cut -c1-400
du -sh "$RCI_CKPT/$NAME" 2>/dev/null
