"""Oracle state22/action10 view over immutable recordings and the existing RGB cache."""
import hashlib,json
from pathlib import Path
import h5py,numpy as np
from dataset_pose_v3 import PoseDataset
from dataset_v2 import Normalizer,ACTION_KEY
from pose_repr import pose8_to_10
from state_repr_v4 import encode_state22,STATE_REPRESENTATION,NORMALIZATION_SCHEMA,STATE_FIELDS,STATE_LOW,STATE_HIGH,TCP_LOW,TCP_HIGH

class StateDataset(PoseDataset):
    def __init__(self,*args,normalizer=None,**kwargs):
        super().__init__(*args,normalizer=None,**kwargs)
        self.audit=dict(self.raw.audit,state_representation=STATE_REPRESENTATION,privileged_policy_input=True,derived_policy_inputs=['obs/images/rgb','obs/ee_pose_base','obs/gripper_opening','privileged/hole_position_base','privileged/peg_pose_base'],hole_position_definition='BASE hole mouth = recorded workpiece origin + workpiece height',state_fields=STATE_FIELDS)
        self.audit['recording_policy_observation_keys']=self.raw.audit.get('policy_observation_keys')
        self.audit['policy_observation_keys']=self.audit['derived_policy_inputs']
        self._truth={}
        for episode in self.episodes:
            with h5py.File(episode.path,'r') as f:
                meta=json.loads(f.attrs['metadata_json']);height=float(meta.get('environment_config',{}).get('WORKPIECE_HEIGHT_M',.032))
                hole=f['privileged/hole_position_base'][:].copy();peg=f['privileged/peg_pose_base'][:]
            if hole.shape!=(episode.transitions+1,3) or peg.shape!=(episode.transitions+1,7) or not np.isfinite(hole).all() or not np.isfinite(peg).all():raise ValueError('Invalid current-frame privileged recording')
            expected_hole=np.asarray(meta['initial_state']['privileged']['hole_position_base'])
            if not np.allclose(hole,expected_hole[None],atol=2e-6,rtol=0):raise ValueError('Recorded hole truth disagrees with fixed grid position')
            if np.any(abs(np.linalg.norm(peg[:,3:7],axis=1)-1)>1e-4):raise ValueError('Invalid peg quaternion')
            hole[:,2]+=height;self._truth[str(episode.path)]=(hole,peg)
        self.normalizer=normalizer
        if normalizer is not None:
            if normalizer.stats.get('schema')!=NORMALIZATION_SCHEMA:raise ValueError('State22 requires its own normalizer')
            normalizer.check(self.audit)
    def encode_state(self,actual,episode,lo,t):
        hole,peg=self._truth[str(episode.path)]
        return encode_state22(actual,hole[lo:t+1],peg[lo:t+1])

class StateNormalizer(Normalizer):
    def __init__(self,stats,mode='physical'):
        if mode!='physical' or stats.get('schema')!=NORMALIZATION_SCHEMA or stats.get('fitted_split')!='train' or stats.get('state_representation')!=STATE_REPRESENTATION:raise ValueError('Require explicit Train-only state22/action10 physical normalization')
        self.stats,self.mode=stats,mode
        for key,width in (('state',22),('action',10)):
            for name in ('mean','std','min','max'):
                value=np.asarray(stats[key][name])
                if value.shape!=(width,) or not np.isfinite(value).all():raise ValueError('Invalid state22/action10 statistics')
            if np.any(np.asarray(stats[key]['std'])<0) or np.any(np.asarray(stats[key]['max'])<stats[key]['min']):raise ValueError('Invalid statistics range')
            self._affine(key)
    def _affine(self,key):
        low=np.asarray(self.stats['physical_bounds'][key]['min'],dtype=float);high=np.asarray(self.stats['physical_bounds'][key]['max'],dtype=float);width=22 if key=='state' else 10
        if low.shape!=(width,) or high.shape!=(width,) or not np.isfinite([low,high]).all() or np.any(high<=low):raise ValueError('Invalid oracle physical bounds')
        return (high+low)/2,(high-low)/2
    def check(self,audit):
        super().check(audit)
        if audit.get('state_representation')!=STATE_REPRESENTATION or audit.get('privileged_policy_input') is not True:raise ValueError('Oracle policy input contract mismatch')
    @classmethod
    def fit(cls,dataset,mode='physical'):
        if dataset.audit['split']!='train':raise ValueError('Train-only fitting required')
        values={'state':[],'action':[]};hashes={}
        for episode in dataset.episodes:
            with h5py.File(episode.path,'r') as f:
                tcp=np.concatenate([f['obs/ee_pose_base'][:episode.transitions],f['obs/gripper_opening'][:episode.transitions]],axis=1);action=pose8_to_10(f[ACTION_KEY][:])
            hole,peg=dataset._truth[str(episode.path)];state=encode_state22(tcp,hole[:episode.transitions],peg[:episode.transitions])
            values['state'].append(state);values['action'].append(action);hashes[str(episode.path)]=hashlib.sha256(state.tobytes()+action.tobytes()).hexdigest()
        stats=dict(schema=NORMALIZATION_SCHEMA,state_representation=STATE_REPRESENTATION,privileged_policy_input=True,state_fields=STATE_FIELDS,fitted_split='train',training_values_sha256=hashes,training_grid_ids=dataset.audit['grid_ids'],full_training_coverage=dataset.audit['full_coverage'],physical_bounds={'state':dict(min=STATE_LOW,max=STATE_HIGH),'action':dict(min=TCP_LOW,max=TCP_HIGH)},**{k:dataset.audit[k] for k in ('clearance_mm','split_manifest_sha256','collection_source_sha256','collection_contract_sha256')})
        for key,parts in values.items():
            a=np.concatenate(parts).astype(np.float64);stats[key]=dict(count=len(a),mean=a.mean(0).tolist(),std=a.std(0).tolist(),min=a.min(0).tolist(),max=a.max(0).tolist());low=np.array(stats['physical_bounds'][key]['min']);high=np.array(stats['physical_bounds'][key]['max'])
            if np.any(a.min(0)<low-1e-6) or np.any(a.max(0)>high+1e-6):raise ValueError('Train state exceeds fixed workspace bounds: '+key)
        return cls(stats,mode)
    @classmethod
    def load(cls,path,mode='physical'):return cls(json.loads(Path(path).read_text()),mode)
