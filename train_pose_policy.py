"""Train V3 pose/RGB interface using existing validated training loop."""
import hashlib
from pathlib import Path
import train_policy as runner
from dataset_pose_v3 import PoseDataset,PoseNormalizer
ROOT=Path(__file__).resolve().parent
original_hashes=runner.source_hashes

def sources():
    result=original_hashes()
    for name in ('pose_repr.py','dataset_pose_v3.py','train_pose_policy.py','training_image_cache.py'):
        result[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return result
runner.AbsoluteTcpDataset=PoseDataset
runner.Normalizer=PoseNormalizer
runner.source_hashes=sources
if __name__=='__main__':runner.main()
