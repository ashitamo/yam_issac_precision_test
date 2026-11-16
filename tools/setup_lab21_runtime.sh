#!/usr/bin/env bash
# Workspace-only overlay for the preinstalled standalone Isaac Sim 4.5 image.
set -euo pipefail
runtime_dir="${YAM_RUNTIME_DIR:-/workspace/yam_runtime21}"
lab_root="${YAM_LAB_ROOT:-/workspace/isaaclab}"
sim_root="${YAM_SIM_ROOT:-/isaac-sim}"
if [[ -d "$runtime_dir" ]] && [[ -n "$(ls -A "$runtime_dir")" ]]; then
    echo "Runtime directory must be empty: $runtime_dir" >&2
    exit 1
fi
mkdir -p "$runtime_dir"
"$sim_root/python.sh" -m pip install --target "$runtime_dir" --no-deps --no-build-isolation \
  numpy==1.26.4 scipy==1.15.3 h5py==3.12.1 trimesh==4.6.8 \
  prettytable==3.3.0 wcwidth==0.9.4 pyglet==1.5.31 einops==0.8.2 \
  flatdict==4.0.1 hidapi==0.14.0.post2 onnx==1.16.1 starlette==0.46.0 \
  'https://github.com/NVIDIA/warp/releases/download/v1.8.1/warp_lang-1.8.1%2Bcu11-py3-none-manylinux2014_x86_64.whl' \
  "$lab_root/source/isaaclab"
