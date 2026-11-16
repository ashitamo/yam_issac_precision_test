#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_dir="${YAM_RUNTIME_DIR:-/workspace/yam_runtime21}"
lab_root="${YAM_LAB_ROOT:-/workspace/isaaclab}"
sim_root="${YAM_SIM_ROOT:-/isaac-sim}"
export PYTHONPATH="$task_root/tools/runtime_bootstrap:$lab_root/source/isaaclab:$runtime_dir${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ALLOW_ROOT=1
export ACCEPT_EULA=Y
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PXR_WORK_THREAD_LIMIT=8
exec "$sim_root/python.sh" "$@"
