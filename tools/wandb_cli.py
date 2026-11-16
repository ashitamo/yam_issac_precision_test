"""Run isolated modern W&B; do not replace Isaac's bundled packages."""
import runpy,sys
from pathlib import Path
SDK=Path('/workspace/yam_wandb_runtime')
if not (SDK/'wandb').is_dir():raise SystemExit('Install isolated W&B first; see docs/WANDB_AND_OUTPUTS.md')
sys.path.insert(0,str(SDK))
sys.argv=['wandb',*sys.argv[1:]]
runpy.run_module('wandb',run_name='__main__')
