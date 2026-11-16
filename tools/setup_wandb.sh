#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$task_root/tools/python_lab21.sh" -m pip install --upgrade --target /workspace/yam_wandb_runtime -r "$task_root/configs/wandb_requirements.txt"
