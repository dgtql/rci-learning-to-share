# Paths and environment variables shared by all setup scripts. Usage: . setup/env.sh
# Models, checkpoints, results and logs are stored under the repository root; the Python environments are in /opt.
export RCI_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export RCI_REPO=$RCI_ROOT/RCI-official
export RCI_DATA=$RCI_ROOT/data
export RCI_RESULTS=$RCI_ROOT/results
export RCI_CKPT=$RCI_ROOT/checkpoints
export RCI_MODELS=$RCI_ROOT/models
export RCI_LOGS=$RCI_ROOT/logs
export RCI_CACHE=/tmp/rci
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export PYTHON=/opt/rci-venv/bin/python
# On WSL, the Windows directories (/mnt/...) are removed from PATH so that a Windows nvcc is not picked up.
export PATH=/opt/rci-venv/bin:$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd:)
# FlashInfer's sampler needs nvcc; use vLLM's PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$RCI_DATA" "$RCI_RESULTS" "$RCI_CKPT" "$RCI_MODELS" "$RCI_LOGS" "$RCI_CACHE"
