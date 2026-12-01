import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
import env_config as cfg
cfg.INSERTION_CENTERING_ENABLED=True
cfg.INSERTION_COMMAND_DEPTH_M=.0318
cfg.INSERTION_RELEASE_CENTER_FRACTION=1.0
from types import ModuleType
class SlowInsertionConfig(ModuleType):
    def __setattr__(self, name, value):
        super().__setattr__(name, .003 if name == "INSERTION_SPEED_M_S" else value)
cfg.__class__ = SlowInsertionConfig
cfg.INSERTION_SPEED_M_S = .003
import record_expert_data
record_expert_data.main()
