"""CPU/PyTorch ACT/DP reader for absolute TCP V2. No simulator is launched."""
import argparse
from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from grid_splits import DEFAULT_MANIFEST, digest, load_manifest

SCHEMA = 'yam_absolute_tcp_rgbd_v2'
ACTION_SCHEMA = 'base_absolute_tcp_pose_opening_v2'
ACTION_KEY = 'actions/tcp_pose_absolute'
POLICY_KEYS = {'obs/images/rgb','obs/joint_position','obs/gripper_opening'}


class EmptySplitError(ValueError):
    pass


@dataclass(frozen=True)
class Episode:
    path: Path
    grid_id: str
    transitions: int


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _runtime_digest(meta):
    """CLI profiles/rates can differ even when the program source is identical."""
    robot={k:v for k,v in meta['robot_config'].items() if not k.endswith(('_path','_dir')) and k!='prim_path'}
    config={k:v for k,v in meta.get('environment_config',{}).items() if not k.endswith(('_PATH','_DIR','_ROOT'))}
    runtime={k:meta.get(k) for k in ('backend','versions','physics_dt_s','servo_period_s','policy_period_s',
                                    'solver_profile','public_quaternion_order','native_quaternion_order')}
    return digest(dict(runtime=runtime,robot_config=robot,environment_config=config))


def inspect_episode(path, entry, point, clearance_mm):
    """Validate commands/clocks without decoding all RGB-D frames into RAM."""
    with h5py.File(path,'r') as f:
        _require(f.attrs.get('schema_version')==SCHEMA and f.attrs.get('action_schema')==ACTION_SCHEMA,
                 'Require absolute TCP V2; legacy/delta data cannot be reinterpreted')
        _require(bool(f.attrs.get('complete',False)),'Partial episode: '+str(path))
        _require(f.attrs.get('coordinate_frame')=='BASE' and f.attrs.get('quaternion_order')=='XYZW',
                 'Require BASE/metres/XYZW contract')
        meta = json.loads(f.attrs['metadata_json'])
        _require(meta.get('action_schema')==ACTION_SCHEMA,'Metadata action schema mismatch')
        _require(meta.get('grid_id')==entry['grid_id'],'Metadata grid ID mismatch')
        _require(bool(f.attrs.get('episode_success'))==bool(entry['episode_success']),'Original success labels disagree')
        _require(abs(float(meta['clearance_mm'])-clearance_mm)<1e-9,'Mixed or incorrect clearance')
        _require(set(meta['policy_observation_keys'])==POLICY_KEYS and meta['privileged_not_policy_input'] is True,
                 'Policy observation contract mismatch')
        _require(np.allclose(meta['initial_state']['privileged']['hole_position_base'],point['hole_position_m'],
                            atol=2e-6,rtol=0),'Grid ID and recorded hole position disagree')
        source = meta['source_sha256']
        _require(isinstance(source,dict) and bool(source),'Missing collection source fingerprint')
        t = len(f[ACTION_KEY])
        _require(t>0 and f[ACTION_KEY].shape==(t,8) and int(f.attrs['transitions'])==t,'Invalid T/action shape')
        _require(entry.get('transitions',t)==t,'Manifest transition count mismatch')
        for key,width in (('joint_position',6),('joint_velocity',6),('gripper_opening',1),('ee_pose_base',7)):
            value=f['obs/'+key][:]
            _require(value.shape==(t+1,width) and np.isfinite(value).all(),'Invalid observation: '+key)
        rgb = f['obs/images/rgb']
        _require(rgb.ndim==4 and rgb.shape[0]==t+1 and rgb.shape[-1]==3 and rgb.dtype==np.uint8,'Invalid RGB layout')
        if 'camera' in meta:
            _require(rgb.shape[1:3]==(meta['camera']['height'],meta['camera']['width']),'RGB and camera metadata disagree')
        for key,dtype in (('depth',np.float32),('depth_valid',np.uint8)):
            image = f['obs/images/'+key]
            _require(image.shape==rgb.shape[:-1] and image.dtype==dtype,'Invalid depth/mask layout')
        a,command=f[ACTION_KEY][:],f['commands/ee_target_base'][:]
        _require(np.isfinite(a).all() and command.shape==(t,7) and np.array_equal(a[:,:7],command),
                 'Accepted actions must exactly equal issued TCP targets')
        _require(np.all(np.abs(np.linalg.norm(a[:,3:7],axis=1)-1)<1e-4),'Invalid absolute quaternion')
        config=meta['robot_config']
        max_open=-2*config['gripper_joint_open_m']-config['gripper_contact_overlap_m']
        _require(np.all(np.abs(a[:,:3])<=2.) and np.all((a[:,7]>=0)&(a[:,7]<=max_open+1e-7)),
                 'Action units or opening bounds invalid')
        obs_time=f['time/observation_s'][:]
        camera_time=f['time/camera_s'][:]
        episode_time=f['time/episode_s'][:]
        frames=f['time/camera_frame'][:]
        for value in (obs_time,camera_time,episode_time,frames):
            _require(value.shape==(t+1,) and np.isfinite(value).all(),'Invalid observation clock shape')
        _require(np.all(np.diff(obs_time)>0) and np.all(np.diff(frames)>0),'Stale observation/camera frame')
        _require(np.allclose(camera_time,obs_time,atol=1e-9,rtol=0) and
                 np.allclose(np.diff(episode_time),np.diff(obs_time),atol=1e-8,rtol=0),'Image/state clocks disagree')
        starts,ends=f['time/action_start_s'][:],f['time/action_end_s'][:]
        _require(starts.shape==(t,) and ends.shape==(t,) and np.array_equal(starts,obs_time[:-1])
                 and np.array_equal(ends,obs_time[1:]),'Action labels are shifted relative to observations')
        period=float(meta['policy_period_s'])
        _require(period>0 and np.allclose(np.diff(obs_time)[:-1],period,atol=1e-8,rtol=0)
                 and 0<ends[-1]-starts[-1]<=period+1e-8,'Invalid policy sampling periods')
        flags=[]
        for key in ('terminated','truncated'):
            value=f[key][:]
            _require(value.shape==(t,) and value.dtype==np.bool_,'Invalid terminal flags')
            flags.append(value)
        done=flags[0]|flags[1]
        _require(not done[:-1].any() and bool(done[-1]),'Episode crosses a reset/terminal boundary')
        if entry['episode_success']:
            _require(bool(flags[0][-1]) and not bool(flags[1][-1]),'Successful episode cannot be truncated')
        indices,counts=f['servo/start_index'][:],f['servo/count'][:]
        _require(indices.shape==(t,) and counts.shape==(t,) and indices.dtype.kind in 'iu'
                 and counts.dtype.kind in 'iu' and np.all(counts>0),'Invalid servo slices')
        _require(np.array_equal(indices,np.r_[0,np.cumsum(counts[:-1])]),'Servo slices overlap or have gaps')
        s=int(counts.sum())
        values={}
        for key,width in (('native_joint_position_targets',8),('feedforward_effort',6),('drive_effort_limits',6),
                          ('joint_actions',7),('measured_joint_position',6)):
            value=f['servo/'+key][:]
            _require(value.shape==(s,width) and np.isfinite(value).all(),'Invalid servo inputs: '+key)
            values[key]=value
        _require(np.array_equal(values['native_joint_position_targets'][:,:6],values['joint_actions'][:,:6]),
                 'Recorded native arm commands disagree')
        _require(np.all(values['drive_effort_limits']>=0) and np.all(np.abs(values['feedforward_effort'])+
                 values['drive_effort_limits']<=config['arm_effort_limit_sim']+1e-5),'Motor budget exceeded')
        stamps,measured=f['servo/command_timestamp_s'][:],f['servo/measured_timestamp_s'][:]
        _require(stamps.shape==(s,) and measured.shape==(s,) and np.isfinite(stamps).all()
                 and np.isfinite(measured).all() and np.all(np.diff(stamps)>0),'Invalid servo clock')
        servo_period,physics_period=float(meta['servo_period_s']),float(meta['physics_dt_s'])
        _require(physics_period>0 and servo_period>=physics_period and
                 abs(servo_period/physics_period-round(servo_period/physics_period))<1e-8 and
                 abs(period/servo_period-round(period/servo_period))<1e-8,'Incompatible physics/servo/policy periods')
        _require(np.allclose(np.diff(stamps),servo_period,atol=1e-8,rtol=0) and
                 np.all(measured-stamps<=servo_period+1e-8),'Servo clock does not match declared rate')
        for i,(offset,count) in enumerate(zip(indices,counts)):
            sl=slice(int(offset),int(offset+count))
            _require(abs(stamps[offset]-starts[i])<=1e-9 and np.all(stamps[sl]<ends[i])
                     and np.all(measured[sl]>stamps[sl]) and np.all(measured[sl]<=ends[i]+1e-9),
                     'Servo timestamps fall outside their policy transition')
        return Episode(Path(path),entry['grid_id'],t),source,_runtime_digest(meta)


def _manifest_inputs(directory,clearance_mm):
    """Resolve worker episodes or explicit campaign cases; never glob retries."""
    raw=json.loads((directory/'manifest.json').read_text())
    if 'episodes' in raw:
        _require(raw.get('schema')==SCHEMA,'Manifest must be absolute TCP V2')
        return [(directory,entry,(directory/entry['file']).resolve()) for entry in raw['episodes']],[]
    _require('cases' in raw,'Unknown dataset manifest format')
    _require(abs(float(raw['clearance_mm'])-clearance_mm)<1e-9,'Mixed or incorrect campaign clearance')
    expected={f'r{r:02d}_c{c:02d}' for r in range(17) for c in range(17)}
    _require(raw.get('expected')==289 and len(raw['cases'])==289
             and {c['grid_id'] for c in raw['cases']}==expected,'Campaign must explicitly list all 289 cases')
    inputs,excluded,workers=[],[],{}
    for case in raw['cases']:
        _require(case['status'] in ('pending','success','task_failure'),'Unknown campaign case status')
        _require(abs(float(case['clearance_mm'])-clearance_mm)<1e-9,'Campaign case clearance mismatch')
        if case['status']=='pending':
            excluded.append(dict(grid_id=case['grid_id'],reason='pending_case'))
            continue
        _require(bool(case['episode_success'])==(case['status']=='success'),'Campaign success labels disagree')
        path=(directory/case['file']).resolve()
        _require(path.is_relative_to(directory),'Campaign episode escapes its dataset directory')
        worker=path.parent
        while worker!=directory and not (worker/'environment_config.json').is_file():
            worker=worker.parent
        _require(worker!=directory,'Campaign case has no worker batch metadata')
        if worker not in workers:
            data=json.loads((worker/'manifest.json').read_text())
            _require(data.get('schema')==SCHEMA and 'episodes' in data,'Campaign worker must be V2 episodes format')
            workers[worker]=data['episodes']
        matches=[entry for entry in workers[worker] if (worker/entry['file']).resolve()==path]
        _require(len(matches)==1,'Campaign reference must match exactly one worker episode')
        entry=matches[0]
        for key in ('grid_id','episode_success','structure_valid','transitions'):
            _require(case[key]==entry[key],'Campaign and worker disagree: '+key)
        inputs.append((worker,entry,path))
    return inputs,excluded


def _verified_inputs(path, clearance_mm):
    """Explicit replay-selected files only; each retains its own producer contract."""
    raw=json.loads(path.read_text())
    _require(raw.get('schema')=='yam_replay_verified_explicit_sources_v1','Unknown verified manifest schema')
    _require(raw.get('runtime_profile')=='fast_cpu16','Require verified CPU16 compatibility')
    selected=raw['datasets'].get(f'{clearance_mm:.2f}',{})
    expected={f'r{r:02d}_c{c:02d}' for r in range(17) for c in range(17)}
    _require(set(selected)==expected,'Verified selection must cover exactly 289 grid positions')
    inputs=[];proofs={};workers={};seen=set()
    for grid_id,selection in sorted(selected.items()):
        _require(selection['origin'] in ('verified_original','verified_replacement'),'Unverified selection')
        episode_path=Path(selection['file']).resolve()
        _require(episode_path not in seen,'Duplicate verified episode file')
        seen.add(episode_path)
        proof_path=Path(selection['validation']).resolve()
        if proof_path not in proofs:
            proofs[proof_path]=json.loads(proof_path.read_text())
        proof=proofs[proof_path]
        _require(proof.get('state')=='completed' and proof.get('device')=='cpu' and
                 proof.get('solver_iterations')==16 and
                 abs(float(proof['clearance_mm'])-clearance_mm)<1e-9,'Invalid replay validation runtime')
        rows=[r for r in proof['rows'] if Path(r['source_file']).resolve()==episode_path and r['grid_id']==grid_id]
        _require(len(rows)==1 and rows[0].get('task_success') is True and
                 rows[0].get('source_unchanged') is True,'Selected file has no successful unchanged-source replay')
        worker=episode_path.parent
        while worker!=worker.parent and not (worker/'environment_config.json').is_file():
            worker=worker.parent
        _require((worker/'environment_config.json').is_file(),'Missing selected batch metadata')
        if worker not in workers:
            manifest=json.loads((worker/'manifest.json').read_text())
            _require(manifest.get('schema')==SCHEMA,'Selected worker must be V2')
            workers[worker]=manifest['episodes']
        entries=[e for e in workers[worker] if (worker/e['file']).resolve()==episode_path]
        _require(len(entries)==1 and entries[0]['grid_id']==grid_id and
                 entries[0]['episode_success'] is True,'Verified selection and worker disagree')
        inputs.append((worker,entries[0],episode_path))
    return inputs,digest(raw)


def build_index(data_dirs, *, split, clearance_mm, split_manifest=DEFAULT_MANIFEST):
    if split not in ('train','val'):
        raise ValueError('Training loader accepts train/val only; final_all is a rollout evaluation protocol')
    if clearance_mm not in (1.,.5,.25,.1):
        raise ValueError('Specify one supported clearance per dataset')
    manifest=load_manifest(split_manifest)
    points={p['grid_id']:p for p in manifest['points']}
    allowed=set(manifest['groups'][split])
    full_grid_ids={f'r{r:02d}_c{c:02d}' for r in range(17) for c in range(17)}
    episodes,excluded,seen=[],[],set()
    source=contract=None
    if isinstance(data_dirs,(str,Path)):
        data_dirs=[data_dirs]
    data_dirs=[Path(d).resolve() for d in data_dirs]
    verified= len(data_dirs)==1 and data_dirs[0].is_file()
    if any(d.is_file() for d in data_dirs) and not verified:
        raise ValueError('Verified manifest must be the sole dataset input')
    sources={};contracts=set();selection_digest=None
    batches={}
    for directory in data_dirs:
        directory=Path(directory).resolve()
        if verified:
            inputs,selection_digest=_verified_inputs(directory,clearance_mm)
            omitted=[]
        else:
            inputs,omitted=_manifest_inputs(directory,clearance_mm)
        excluded.extend(omitted)
        for worker,entry,path in inputs:
            if worker not in batches:
                batch=json.loads((worker/'environment_config.json').read_text())
                _require(batch.get('action_schema')==ACTION_SCHEMA,'Batch metadata must be absolute TCP V2')
                _require(abs(float(batch['clearance_mm'])-clearance_mm)<1e-9,'Mixed or incorrect clearance')
                if verified:
                    _require(abs(float(batch['policy_period_s'])-1/30)<1e-9,
                             'Verified training view requires 30 Hz actions')
                fingerprint=batch['source_sha256']
                _require(isinstance(fingerprint,dict) and bool(fingerprint),'Missing batch source fingerprint')
                if not verified and source is not None and source!=fingerprint:
                    raise ValueError('Mixed collection source versions within one dataset')
                source=fingerprint
                signature=_runtime_digest(batch)
                if not verified and contract is not None and contract!=signature:
                    raise ValueError('Mixed collection runtime/control settings within one dataset')
                contract=signature
                batches[worker]=(fingerprint,signature)
                sources[digest(fingerprint)]=fingerprint;contracts.add(signature)
            source,contract=batches[worker]
            grid_id=entry['grid_id']
            if manifest['side_count']==9 and grid_id not in points:
                _require(grid_id in full_grid_ids,'Unknown grid ID: '+grid_id)
                excluded.append(dict(file=str(path),reason='outside_selected_grid'))
                continue
            _require(grid_id in points,'Unknown grid ID: '+grid_id)
            _require(path.is_relative_to(worker),'Episode file escapes its data directory')
            _require(path not in seen,'Duplicate episode file: '+str(path))
            seen.add(path)
            if grid_id not in allowed:
                excluded.append(dict(file=str(path),reason='other_split'))
                continue
            if not entry['episode_success']:
                excluded.append(dict(file=str(path),reason='original_task_failure'))
                continue
            _require(entry.get('structure_valid') is True,'Episode was not structurally validated')
            episode,fingerprint,signature=inspect_episode(path,entry,points[grid_id],clearance_mm)
            _require(source==fingerprint,'Episode and batch collection sources disagree')
            _require(contract==signature,'Episode and batch runtime/control settings disagree')
            episodes.append(episode)
    if verified:
        source={'verified_source_versions':dict(sorted(sources.items()))}
        contract=digest(dict(runtime_contracts=sorted(contracts),selection_manifest_sha256=selection_digest))
    episodes.sort(key=lambda e:(e.grid_id,str(e.path)))
    available={e.grid_id for e in episodes}
    audit=dict(split=split,clearance_mm=clearance_mm,split_manifest_sha256=digest(manifest),
        collection_source_sha256=source,collection_contract_sha256=contract,
        verified_selection_sha256=selection_digest,collection_runtime_contracts=sorted(contracts),
        expected_positions=len(allowed),available_positions=len(available),
        missing_grid_ids=sorted(allowed-available),full_coverage=available==allowed,
        episodes=len(episodes),transitions=sum(e.transitions for e in episodes),excluded=excluded,
        grid_ids=sorted(available),policy_observation_keys=sorted(POLICY_KEYS),action_schema=ACTION_SCHEMA)
    return episodes,audit


class AbsoluteTcpDataset(Dataset):
    """Shared ACT/DP windows. RGB/state only; no privileged or future observation."""
    def __init__(self,data_dirs,*,split,clearance_mm,split_manifest=DEFAULT_MANIFEST,
                 observation_horizon=1,action_horizon=16,stride=1,normalizer=None,require_full_coverage=True):
        if min(observation_horizon,action_horizon,stride)<1 or any(
                not isinstance(x,int) for x in (observation_horizon,action_horizon,stride)):
            raise ValueError('Horizons and stride must be positive integers')
        self.episodes,self.audit=build_index(data_dirs,split=split,clearance_mm=clearance_mm,split_manifest=split_manifest)
        if not self.episodes:
            raise EmptySplitError(f'No successful {split} episodes; missing {self.audit["expected_positions"]} grid positions. No fallback to Train.')
        if require_full_coverage and not self.audit['full_coverage']:
            raise ValueError('Incomplete split coverage: '+str(self.audit['missing_grid_ids']))
        self.observation_horizon,self.action_horizon,self.stride=observation_horizon,action_horizon,stride
        self.normalizer=normalizer
        if normalizer is not None:
            normalizer.check(self.audit)
        self.ends=np.cumsum([(e.transitions+stride-1)//stride for e in self.episodes]).tolist()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self,index):
        if index<0:
            index+=len(self)
        if not 0<=index<len(self):
            raise IndexError(index)
        row=bisect_right(self.ends,index)
        previous=0 if row==0 else self.ends[row-1]
        t=(index-previous)*self.stride
        episode=self.episodes[row]
        lo=max(0,t-self.observation_horizon+1)
        hi=min(episode.transitions,t+self.action_horizon)
        def padded(array,size,left):
            missing=size-len(array)
            repeat=np.repeat(array[:1] if left else array[-1:],missing,axis=0)
            return np.concatenate([repeat,array] if left else [array,repeat],axis=0)
        # No HDF5 handles survive __getitem__; safe for fork/spawn DataLoader workers.
        cache_path=getattr(self,'image_cache_paths',{}).get(str(episode.path))
        with h5py.File(cache_path or episode.path,'r') as f:
            rgb=padded(f['obs/images/rgb'][lo:t+1],self.observation_horizon,True)
            state=np.concatenate([f['obs/joint_position'][lo:t+1],f['obs/gripper_opening'][lo:t+1]],axis=1)
            state=padded(state,self.observation_horizon,True)
            actions=padded(f[ACTION_KEY][t:hi],self.action_horizon,False)
            obs_time=padded(f['time/observation_s'][lo:t+1],self.observation_horizon,True)
            action_time=padded(f['time/action_start_s'][t:hi],self.action_horizon,False)
        if self.normalizer is not None:
            state=self.normalizer.transform(state,'state')
            actions=self.normalizer.transform(actions,'action')
        obs_valid=np.arange(self.observation_horizon)>=self.observation_horizon-(t-lo+1)
        action_valid=np.arange(self.action_horizon)<hi-t
        return dict(observations=dict(rgb=torch.from_numpy(np.moveaxis(rgb,-1,1).copy()).float()/(1. if cache_path else 255.),
                    state=torch.from_numpy(state.astype(np.float32))),
            actions=torch.from_numpy(actions.astype(np.float32)),observation_valid=torch.from_numpy(obs_valid),
            action_valid=torch.from_numpy(action_valid),is_pad=torch.from_numpy(~action_valid),
            observation_timestamp_s=torch.from_numpy(obs_time),action_timestamp_s=torch.from_numpy(action_time),
            episode_index=row,transition_index=t,grid_id=episode.grid_id)


class Normalizer:
    """Train-only statistics, shared by ACT standardization and DP min/max scaling."""
    def __init__(self,stats,mode='standard'):
        if mode not in ('standard','minmax') or stats.get('schema')!='yam_v2_normalization_v1' or stats.get('fitted_split')!='train':
            raise ValueError('Require train-only V2 statistics and an explicit normalization mode')
        self.stats,self.mode=stats,mode
        for name,width in (('state',7),('action',8)):
            for key in ('mean','std','min','max'):
                value=np.asarray(stats[name][key],dtype=float)
                _require(value.shape==(width,) and np.isfinite(value).all(),'Invalid normalization statistics')
            _require(np.all(np.asarray(stats[name]['std'])>=0) and
                     np.all(np.asarray(stats[name]['max'])>=stats[name]['min']),'Invalid normalization range')

    def check(self,audit):
        for key in ('clearance_mm','split_manifest_sha256','collection_source_sha256','collection_contract_sha256'):
            _require(self.stats.get(key)==audit[key],'Normalization provenance mismatch: '+key)

    def _affine(self,key):
        stats=self.stats[key]
        if self.mode=='standard':
            center,scale=np.asarray(stats['mean']),np.asarray(stats['std'])
        else:
            low,high=np.asarray(stats['min']),np.asarray(stats['max'])
            center,scale=(high+low)/2,(high-low)/2
        return center,np.where(scale>1e-8,scale,1.)

    def transform(self,values,key):
        center,scale=self._affine(key)
        return ((np.asarray(values)-center)/scale).astype(np.float32)

    def inverse(self,values,key):
        center,scale=self._affine(key)
        return (np.asarray(values)*scale+center).astype(np.float32)

    def save(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8') as stream:
            json.dump(self.stats,stream,indent=2)

    @classmethod
    def load(cls,path,mode='standard'):
        return cls(json.loads(Path(path).read_text()),mode)

    @classmethod
    def fit(cls,dataset,mode='standard'):
        if dataset.audit['split']!='train':
            raise ValueError('Normalization may only be fitted on Train episodes')
        totals={}
        hashes={}
        for episode in dataset.episodes:
            with h5py.File(episode.path,'r') as f:
                arrays=dict(action=f[ACTION_KEY][:].astype(np.float64),state=np.concatenate([
                    f['obs/joint_position'][:episode.transitions],f['obs/gripper_opening'][:episode.transitions]],axis=1).astype(np.float64))
            h=hashlib.sha256()
            for key,value in arrays.items():
                h.update(value.tobytes())
                count=len(value);mean=value.mean(axis=0);m2=((value-mean)**2).sum(axis=0)
                if key not in totals:
                    totals[key]=dict(count=count,mean=mean,m2=m2,min=value.min(axis=0),max=value.max(axis=0))
                else:
                    old=totals[key];delta=mean-old['mean'];n=old['count']+count
                    old['m2']+=m2+delta**2*old['count']*count/n
                    old['mean']+=delta*count/n;old['count']=n
                    old['min']=np.minimum(old['min'],value.min(axis=0));old['max']=np.maximum(old['max'],value.max(axis=0))
            hashes[str(episode.path)]=h.hexdigest()
        stats=dict(schema='yam_v2_normalization_v1',fitted_split='train',
            **{key:dataset.audit[key] for key in ('clearance_mm','split_manifest_sha256','collection_source_sha256','collection_contract_sha256')},
            training_grid_ids=dataset.audit['grid_ids'],full_training_coverage=dataset.audit['full_coverage'],
            training_values_sha256=hashes)
        for key,value in totals.items():
            stats[key]=dict(count=value['count'],mean=value['mean'].tolist(),
                std=np.sqrt(value['m2']/value['count']).tolist(),min=value['min'].tolist(),max=value['max'].tolist())
        return cls(stats,mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dirs',nargs='+',type=Path,required=True)
    parser.add_argument('--split_manifest',type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument('--split',choices=['train','val'],required=True)
    parser.add_argument('--clearance_mm',type=float,required=True)
    parser.add_argument('--observation_horizon',type=int,default=2)
    parser.add_argument('--action_horizon',type=int,default=16)
    parser.add_argument('--index_only',action='store_true')
    parser.add_argument('--allow_partial',action='store_true',help='Explicit pilot mode; formal datasets require all split positions')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--fit_stats',type=Path)
    group.add_argument('--stats',type=Path)
    parser.add_argument('--normalization',choices=['standard','minmax'],default='standard')
    parser.add_argument('--num_workers',type=int,default=0)
    parser.add_argument('--batch_size',type=int,default=2)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report path')
    if args.index_only and (args.fit_stats or args.stats):
        parser.error('Index-only mode does not fit or apply normalization')
    if args.index_only:
        _,report=build_index(args.data_dirs,split=args.split,clearance_mm=args.clearance_mm,split_manifest=args.split_manifest)
    else:
        normalizer=Normalizer.load(args.stats,args.normalization) if args.stats else None
        dataset=AbsoluteTcpDataset(args.data_dirs,split=args.split,clearance_mm=args.clearance_mm,
            split_manifest=args.split_manifest,observation_horizon=args.observation_horizon,
            action_horizon=args.action_horizon,normalizer=normalizer,require_full_coverage=not args.allow_partial)
        if args.fit_stats:
            normalizer=Normalizer.fit(dataset,args.normalization)
            normalizer.save(args.fit_stats)
            dataset.normalizer=normalizer
        from torch.utils.data import DataLoader
        iterator=iter(DataLoader(dataset,batch_size=args.batch_size,num_workers=args.num_workers,shuffle=False))
        batch=next(iterator)
        del iterator
        last=dataset[-1]
        report=dict(dataset.audit,windows=len(dataset),observation_horizon=args.observation_horizon,
            action_horizon=args.action_horizon,normalization=normalizer.mode if normalizer else 'raw_SI',
            batch_shapes=dict(rgb=list(batch['observations']['rgb'].shape),state=list(batch['observations']['state'].shape),
                              actions=list(batch['actions'].shape),is_pad=list(batch['is_pad'].shape)),
            last_window_real_actions=int(last['action_valid'].sum()),num_workers=args.num_workers)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('missing_grid_ids','excluded','collection_source_sha256')},indent=2))


if __name__=='__main__':
    main()
