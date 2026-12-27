#!/usr/bin/env bash
# Generations 1 and 2 of a further lineage (default l1, training seed 1). Uses the untrained model's harvest from
# 07_gen1_rows.sh; the official operator samples new first turns and builds new rows. Steps whose output exists
# are skipped.
# Usage: 13_lineage.sh [LINEAGE] [SEED]
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
L=${1:-l1}; SEED=${2:-1}
LOG=$RCI_LOGS/recursion; mkdir -p "$LOG"
R=$RCI_RESULTS/recursion/standard4/rows
export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"

rows() {  # rows GEN SERVED: build the rows of generation GEN with SERVED online
  local gen=$1 served=$2 i=0
  scripts/launch/serve.sh stop $served > /dev/null 2>&1
  scripts/launch/serve.sh start $served --gpus 0 || { echo "SERVER FAILED $served"; tail -n 30 "$RCI_LOGS"/serve/${served}_*.log | cut -c1-300; return 1; }
  export RCI_BASE_URLS=$(cat "$RCI_RESULTS/.urls/$served.txt")
  if [ "$gen" = G2 ]; then
    for SET in splitbench splitbench_control; do
      t0=$(date +%s)
      python -m rci.run --task hiddenbench \
        --task-kwargs "{\"profile\": \"hidden\", \"confidence\": true, \"hint\": true, \"root\": \"$RCI_DATA/$SET/train\"}" \
        --protocol debate --protocol-kwargs '{"rounds": 3}' --n-agents 4 --seeds 32,33 --base-urls "$RCI_BASE_URLS" --model $served \
        --out "$RCI_RESULTS/recursion/standard4/harvest/$served/${SET}_train" --max-actions 16 --max-steps 24 \
        --concurrency ${CONC:-24} --save-transcripts --capture > "$LOG/harvest_g1_${L}_free3_$SET.log" 2>&1
      echo "harvest G1 $L free3 $SET: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 1 "$LOG/harvest_g1_${L}_free3_$SET.log" | cut -c1-300
    done
  fi
  python experiments/recursion.py rows --chain standard4 --gen $gen --lineage $L > "$LOG/rows_${gen}_$L.cmds"
  while IFS= read -r line; do
    i=$((i + 1)); t0=$(date +%s)
    bash -c "$line" > "$LOG/rows_${gen}_${L}_$i.log" 2>&1
    echo "rows $gen $L step $i: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 4 "$LOG/rows_${gen}_${L}_$i.log" | cut -c1-600
  done < "$LOG/rows_${gen}_$L.cmds"
  scripts/launch/serve.sh stop $served > /dev/null 2>&1
}

G1=qwen3.5-4b-g1-$L; G2=qwen3.5-4b-g2-$L
[ -f "$R/G1_$L.jsonl" ] || rows G1 qwen3.5-4b
[ -f "$R/G1_$L.jsonl" ] || { echo "no G1 rows, stopping"; exit 1; }
echo "G1 rows: $(wc -l < "$R/G1_$L.jsonl")"
[ -d "$RCI_CKPT/$G1/hf" ] || bash "$RCI_ROOT/setup/train_lora.sh" "$R/G1_$L.jsonl" "$RCI_MODELS/Qwen3.5-4B" $G1 --steps 240 --lr 1e-4 --rank 16 --seed $SEED
[ -d "$RCI_CKPT/$G1/hf" ] || { echo "no G1 weights, stopping"; exit 1; }
bash "$RCI_ROOT/setup/eval_free3.sh" $G1
[ -f "$R/G2_$L.jsonl" ] || rows G2 $G1
[ -f "$R/G2_$L.jsonl" ] || { echo "no G2 rows, stopping"; exit 1; }
echo "G2 rows: $(wc -l < "$R/G2_$L.jsonl")"
[ -d "$RCI_CKPT/$G2/hf" ] || bash "$RCI_ROOT/setup/train_lora.sh" "$R/G2_$L.jsonl" "$RCI_CKPT/$G1/hf" $G2 --steps 240 --lr 1e-4 --rank 16 --seed $SEED
[ -d "$RCI_CKPT/$G2/hf" ] || { echo "no G2 weights, stopping"; exit 1; }
bash "$RCI_ROOT/setup/eval_free3.sh" $G2
