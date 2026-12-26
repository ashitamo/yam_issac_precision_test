#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
venv="${HOME}/hil-yam-gpu"
export CUDA_ROOT="$venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [[ -z "${XLA_FLAGS:-}" ]]; then
    export XLA_FLAGS=--xla_gpu_autotune_level=0
fi
exec "$venv/bin/python" -u ./compare_hil_conservative.py "$@"
