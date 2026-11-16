"""V3 learning view of immutable V2 recordings: RGB2 + measured TCP pose10."""
import hashlib
import h5py
import numpy as np
import torch
from torch.nn import functional as F
from dataset_v2 import AbsoluteTcpDataset,Normalizer,ACTION_KEY
from pose_repr import pose8_to_10

REPRESENTATION='base_absolute_tcp_rot6d_opening_v3'
IMAGE_SIZE=(180,320)

class PoseDataset:
    def __init__(self,*args,normalizer=None,**kwargs):
        self.raw=AbsoluteTcpDataset(*args,normalizer=None,**kwargs)
        if self.raw.observation_horizon!=2:raise ValueError('V3 comparison requires exactly2 observations')
        self.normalizer=normalizer
        if normalizer is not None:normalizer.check(self.audit)
    def __getattr__(self,name):
        raw=self.__dict__.get('raw')
        if raw is None:raise AttributeError(name)
        return getattr(raw,name)
    def __len__(self):return len(self.raw)
    def __getitem__(self,index):
        item=self.raw[index];t=item['transition_index'];episode=self.episodes[item['episode_index']];lo=max(0,t-1)
        with h5py.File(episode.path,'r') as f:
            actual=np.concatenate([f['obs/ee_pose_base'][lo:t+1],f['obs/gripper_opening'][lo:t+1]],axis=1)
        state=pose8_to_10(actual)
        if len(state)==1:state=np.repeat(state,2,axis=0)
        action=pose8_to_10(item['actions'].numpy())
        if self.normalizer is not None:
            state=self.normalizer.transform(state,'state');action=self.normalizer.transform(action,'action')
        item['observations']['state']=torch.from_numpy(state)
        item['observations']['rgb']=F.interpolate(item['observations']['rgb'],size=IMAGE_SIZE,mode='bilinear',align_corners=False)
        item['actions']=torch.from_numpy(action)
        return item

class PoseNormalizer(Normalizer):
    def __init__(self,stats,mode='standard'):
        if mode not in ('standard','minmax') or stats.get('schema')!='yam_pose10_normalization_v3' or stats.get('fitted_split')!='train':raise ValueError('Require Train-only V3 pose normalization')
        self.stats,self.mode=stats,mode
        for key in ('state','action'):
            for name in ('mean','std','min','max'):
                a=np.asarray(stats[key][name])
                if a.shape!=(10,) or not np.isfinite(a).all():raise ValueError('Invalid pose10 statistics')
            if np.any(np.asarray(stats[key]['std'])<0) or np.any(np.asarray(stats[key]['min'])>np.asarray(stats[key]['max'])):raise ValueError('Invalid statistics range')
    @classmethod
    def fit(cls,dataset,mode='standard'):
        if dataset.audit['split']!='train':raise ValueError('Train-only normalization')
        values={'state':[],'action':[]};hashes={}
        for e in dataset.episodes:
            with h5py.File(e.path,'r') as f:
                state=pose8_to_10(np.concatenate([f['obs/ee_pose_base'][:e.transitions],f['obs/gripper_opening'][:e.transitions]],axis=1))
                action=pose8_to_10(f[ACTION_KEY][:])
            values['state'].append(state);values['action'].append(action)
            hashes[str(e.path)]=hashlib.sha256(state.tobytes()+action.tobytes()).hexdigest()
        stats=dict(schema='yam_pose10_normalization_v3',representation=REPRESENTATION,fitted_split='train',training_values_sha256=hashes,
            training_grid_ids=dataset.audit['grid_ids'],full_training_coverage=dataset.audit['full_coverage'],
            **{k:dataset.audit[k] for k in ('clearance_mm','split_manifest_sha256','collection_source_sha256','collection_contract_sha256')})
        for key,parts in values.items():
            a=np.concatenate(parts).astype(np.float64)
            stats[key]={'count':len(a),'mean':a.mean(0).tolist(),'std':a.std(0).tolist(),'min':a.min(0).tolist(),'max':a.max(0).tolist()}
        return cls(stats,mode)
