"""Official ACT/DP training entry with explicitly privileged state22 inputs."""
import hashlib
from pathlib import Path
import train_policy as runner
from dataset_state_v4 import StateDataset,StateNormalizer
ROOT=Path(__file__).resolve().parent
original_hashes=runner.source_hashes
def sources():
    result=original_hashes()
    for name in ('pose_repr.py','dataset_pose_v3.py','state_repr_v4.py','dataset_state_v4.py','train_state_policy.py','training_image_cache.py'):
        result[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return result
runner.AbsoluteTcpDataset=StateDataset;runner.Normalizer=StateNormalizer;runner.source_hashes=sources
if __name__=='__main__':runner.main()
