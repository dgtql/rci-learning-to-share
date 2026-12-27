#!/usr/bin/env bash
# Generation N (N >= 3) of a lineage, with the recipe of generation 2: generation N-1 plays the training tasks in
# free debate, the official operator builds rows from its verified turns, LoRA trains generation N from it, then
# evaluation. Harvest seeds are 28+2N and 29+2N (34, 35 for generation 3; 36, 37 for generation 4).
# Usage: 15_gen_n.sh LINEAGE SEED N
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
cd "$RCI_REPO"
L=$1; SEED=$2; N=$3; P=$((N - 1))
HS="$((28 + 2 * N)),$((29 + 2 * N))"
SERVED=qwen3.5-4b-g$P-$L
NAME=qwen3.5-4b-g$N-$L
LOG=$RCI_LOGS/recursion; mkdir -p "$LOG"
H=$RCI_RESULTS/recursion/standard4/harvest
R=$RCI_RESULTS/recursion/standard4/rows
ROWS=$R/G${N}_$L.jsonl
DATA=$RCI_DATA/splitbench/train,$RCI_DATA/splitbench_control/train
[ -d "$RCI_CKPT/$SERVED/hf" ] || { echo "parent $SERVED missing, stopping"; exit 1; }
if [ ! -f "$ROWS" ]; then
  export VLLM_EXTRA="--max-model-len ${MAX_LEN:-40960} --gpu-memory-utilization ${GPU_UTIL:-0.86} --max-num-seqs ${MAX_SEQS:-32}"
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
  scripts/launch/serve.sh start $SERVED --gpus 0 || { echo "SERVER FAILED"; tail -n 30 "$RCI_LOGS"/serve/${SERVED}_*.log | cut -c1-300; exit 1; }
  export RCI_BASE_URLS=$(cat "$RCI_RESULTS/.urls/$SERVED.txt")
  for SET in splitbench splitbench_control; do
    t0=$(date +%s)
    python -m rci.run --task hiddenbench \
      --task-kwargs "{\"profile\": \"hidden\", \"confidence\": true, \"hint\": true, \"root\": \"$RCI_DATA/$SET/train\"}" \
      --protocol debate --protocol-kwargs '{"rounds": 3}' --n-agents 4 --seeds $HS --base-urls "$RCI_BASE_URLS" --model $SERVED \
      --out "$H/$SERVED/${SET}_train" --max-actions 16 --max-steps 24 \
      --concurrency ${CONC:-24} --save-transcripts --capture > "$LOG/harvest_g${P}_${L}_free3_$SET.log" 2>&1
    echo "harvest G$P $L free3 $SET: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 1 "$LOG/harvest_g${P}_${L}_free3_$SET.log" | cut -c1-300
  done
  t0=$(date +%s)
  python -m rci.recursion.resample --harvest "$H/qwen3.5-4b/splitbench_train,$H/qwen3.5-4b/splitbench_control_train" --data "$DATA" \
    --base-urls "$RCI_BASE_URLS" --model $SERVED --k 4 --protocols a --criterion strict --transplant-f \
    --out "$R/G${N}_${L}_first.jsonl" > "$LOG/rows_G${N}_${L}_1.log" 2>&1
  echo "rows G$N $L step 1: exit $? in $(( $(date +%s) - t0 )) s"; tail -n 2 "$LOG/rows_G${N}_${L}_1.log" | cut -c1-400
  python -m rci.recursion.commit_rows build --harvest "$H/$SERVED/splitbench_train,$H/$SERVED/splitbench_control_train" --data "$DATA" \
    --seeds $HS --w-rows "$R/G${N}_${L}_first.jsonl" --share 0.25 --weighting rows --tokenizer "$RCI_CKPT/$SERVED/hf" \
    --out "$ROWS" > "$LOG/rows_G${N}_${L}_2.log" 2>&1
  echo "rows G$N $L step 2: exit $?"; tail -n 2 "$LOG/rows_G${N}_${L}_2.log" | cut -c1-400
  scripts/launch/serve.sh stop $SERVED > /dev/null 2>&1
fi
[ -f "$ROWS" ] || { echo "no G$N rows, stopping"; exit 1; }
echo "G$N rows: $(wc -l < "$ROWS")"
[ -d "$RCI_CKPT/$NAME/hf" ] || bash "$RCI_ROOT/setup/train_lora.sh" "$ROWS" "$RCI_CKPT/$SERVED/hf" $NAME --steps 240 --lr 1e-4 --rank 16 --seed $SEED
[ -d "$RCI_CKPT/$NAME/hf" ] || { echo "no G$N weights, stopping"; exit 1; }
bash "$RCI_ROOT/setup/eval_free3.sh" $NAME
