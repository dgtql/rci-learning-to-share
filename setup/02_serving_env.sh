#!/usr/bin/env bash
# Serving environment (/opt/rci-venv): vLLM 0.32.0 and PyTorch as CUDA 12.9 builds, which run on NVIDIA drivers
# older than 580. With driver 580 or newer the default CUDA 13 wheel also works: pip install "vllm==0.32.0".
# Training has its own environment (03_train_env.sh).
set -uo pipefail
. "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
WHEEL=https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
pip install "$WHEEL" --extra-index-url https://download.pytorch.org/whl/cu129 > "$RCI_LOGS/pip_serving.log" 2>&1
echo "pip exit: $?"; tail -n 3 "$RCI_LOGS/pip_serving.log" | cut -c1-600
# torchcodec (audio/video decoding) has no CUDA 12.9 build of this version and is not needed to serve text.
pip uninstall -y torchcodec >> "$RCI_LOGS/pip_serving.log" 2>&1
python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda available", torch.cuda.is_available())
x = torch.randn(2000, 2000, device="cuda")
print("gpu matmul ok", float((x @ x).mean()), "|", torch.cuda.get_device_name(0))
import vllm, vllm._C_stable_libtorch
print("vllm", vllm.__version__, "native extension ok")
import vllm.entrypoints.openai.api_server
print("vllm server entry point imports")
EOF
du -sh /opt/rci-venv
