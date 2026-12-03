#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
uv_bin="${HOME}/.local/bin/uv"
venv="${HOME}/hil-yam-gpu"

if [[ ! -x "$uv_bin" ]]; then
    curl -fsSL https://astral.sh/uv/install.sh | sh
fi
if [[ ! -x "$venv/bin/python" ]]; then
    "$uv_bin" venv --python 3.11 "$venv"
fi

# Build on the Linux filesystem so setuptools can replace egg-info files.
source_dir=./outputs/hil-serl-upstream/serl_launcher
build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT
cp -r "$source_dir/setup.py" "$source_dir/serl_launcher" "$build_dir/"

# TensorFlow is imported by upstream utilities, but the learner runs on JAX.
# Keep TensorFlow's CUDA libraries out of the same process.
if "$uv_bin" pip show --python "$venv/bin/python" tensorflow >/dev/null 2>&1; then
    "$uv_bin" pip uninstall --python "$venv/bin/python" tensorflow
fi
"$uv_bin" pip install --python "$venv/bin/python" \
    'numpy<2' 'jax[cuda12]==0.4.35' flax==0.10.2 optax==0.2.4 chex==0.1.88 distrax==0.1.5 \
    tensorflow-cpu==2.18.1 tensorflow-probability==0.25.0 gymnasium==0.29.1 \
    absl-py natsort tqdm wandb einops imageio matplotlib ml_collections 'opencv-python<4.12' \
    "$build_dir"
"$uv_bin" pip install --python "$venv/bin/python" --no-deps tf-keras==2.18.0

CUDA_ROOT="$venv/lib/python3.11/site-packages/nvidia/cuda_nvcc" \
    JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false "$venv/bin/python" -c \
    'import tensorflow as tf; import jax, jax.numpy as jnp; assert not tf.test.is_built_with_cuda(); print(jax.devices()); print(jax.jit(lambda x: x @ x)(jnp.eye(32)).block_until_ready().device)'
