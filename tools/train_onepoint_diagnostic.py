"""Explicit one-Train/one-Val-grid diagnostic using official policy training."""
import argparse,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import train_pose_policy
from dataset_pose_v3 import PoseDataset
from grid_splits import load_manifest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pose_repr import pose10_to_8,pose8_to_10
p=argparse.ArgumentParser(add_help=False);p.add_argument('--train_grid_id',default='r08_c08');p.add_argument('--val_grid_id',default='r08_c09');p.add_argument('--state_rotation_jitter_deg',type=float,default=0.);a,remaining=p.parse_known_args();sys.argv=[sys.argv[0],*remaining]
if not 0<=a.state_rotation_jitter_deg<=.1:raise ValueError('Diagnostic jitter must be 0–0.1 degree')
manifest=load_manifest()
if a.train_grid_id not in manifest['groups']['train'] or a.val_grid_id not in manifest['groups']['val']:raise ValueError('Diagnostic points must respect the original split')
class OnePointDataset(PoseDataset):
 def __init__(self,*args,split,**kwargs):
  kwargs['require_full_coverage']=False;super().__init__(*args,split=split,**kwargs)
  selected=a.train_grid_id if split=='train' else a.val_grid_id
  episodes=[e for e in self.raw.episodes if e.grid_id==selected]
  if len(episodes)!=1:raise ValueError('Need exactly one accepted episode at '+selected)
  self.raw.episodes=episodes;self.raw.ends=np.cumsum([(e.transitions+self.raw.stride-1)//self.raw.stride for e in episodes]).tolist()
  self.raw.audit=dict(self.raw.audit,grid_ids=[selected],available_positions=1,episodes=1,transitions=episodes[0].transitions,full_coverage=False,
      missing_grid_ids=[x for x in manifest['groups'][split] if x!=selected],diagnostic_scope='onepoint_only_not_formal_training')
 def __getitem__(self,index):
  item=super().__getitem__(index)
  if self.audit['split']=='train' and a.state_rotation_jitter_deg:
   state=item['observations']['state'].numpy()
   if self.normalizer is not None:state=self.normalizer.inverse(state,'state')
   pose=pose10_to_8(state)
   # Same perturbation for both history frames; no invented angular velocity.
   jitter=Rotation.from_rotvec(np.random.normal(0,np.deg2rad(a.state_rotation_jitter_deg),3))
   pose[:,3:7]=(jitter*Rotation.from_quat(pose[:,3:7])).as_quat()
   state=pose8_to_10(pose)
   if self.normalizer is not None:state=self.normalizer.transform(state,'state')
   item['observations']['state']=torch.from_numpy(state.astype(np.float32))
  return item
train_pose_policy.runner.AbsoluteTcpDataset=OnePointDataset
old_sources=train_pose_policy.runner.source_hashes
def sources():
 result=old_sources();result['tools/train_onepoint_diagnostic.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();return result
train_pose_policy.runner.source_hashes=sources
if __name__=='__main__':train_pose_policy.runner.main()
