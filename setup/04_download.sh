#!/usr/bin/env bash
# Download the base model into models/ and HiddenBench into data/hiddenbench/, with the scripts of the official RCI code.
# Usage: 04_download.sh [MODEL]   (default qwen3.5-4b)
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
MODEL=${1:-qwen3.5-4b}
python scripts/data/download_models.py "$MODEL" > "$RCI_LOGS/download_$MODEL.log" 2>&1
echo "download exit: $?"
tail -n 3 "$RCI_LOGS/download_$MODEL.log"
du -sh "$RCI_MODELS"/*
[ -f "$RCI_DATA/hiddenbench/benchmark.json" ] || python scripts/data/prepare_hiddenbench.py
ls "$RCI_DATA/hiddenbench"
