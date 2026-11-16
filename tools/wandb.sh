#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$task_root/tools/python_lab21.sh" "$task_root/tools/wandb_cli.py" "$@"
