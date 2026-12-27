#!/usr/bin/env bash
# Training environment (/opt/rci-train). It is separate from the serving environment because vLLM 0.32.0 needs
# transformers < 5.20 and the official RCI trainer pins 5.20.2. PyTorch is the CUDA 12.9 build, as for serving.
# peft and bitsandbytes provide LoRA and optional 4-bit QLoRA training.
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
V=/opt/rci-train
[ -d $V ] || python3 -m venv $V
{
  $V/bin/pip install -U pip wheel
  $V/bin/pip install "torch==2.13.0" --index-url https://download.pytorch.org/whl/cu129
  $V/bin/pip install "transformers==5.20.2" "accelerate>=1.0" "safetensors>=0.4" "flash-linear-attention==0.5.2" peft bitsandbytes datasets
  $V/bin/pip install -e "$RCI_REPO" --no-deps
  $V/bin/pip install pyyaml tiktoken numpy openai aiohttp httpx
} > "$RCI_LOGS/pip_train_env.log" 2>&1
echo "pip exit: $?"; tail -n 3 "$RCI_LOGS/pip_train_env.log" | cut -c1-500
$V/bin/python - <<'EOF'
import torch, transformers, peft, bitsandbytes
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__,
      "| peft", peft.__version__, "| bitsandbytes", bitsandbytes.__version__)
import rci.train.sft
print("rci.train.sft imports")
EOF
du -sh $V
