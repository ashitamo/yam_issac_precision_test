"""Read-only, stage-wise motion and waiting audit; never reads image datasets."""
import json,csv,sys
from pathlib import Path
import h5py,numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]

def rotation_speed(q,dt):
 return (Rotation.from_quat(q[:-1]).inv()*Rotation.from_quat(q[1:])).magnitude()*180/np.pi/dt

def runs(mask,dt):
 edges=np.diff(np.r_[False,mask,False].astype(int));starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
 return [(int(a),int(b),float(dt[a:b].sum())) for a,b in zip(starts,ends)]

def main():
 manifest=ROOT/'outputs/replay_repair_20261116_001/coverage_manifest.json';selected=json.loads(manifest.read_text())['datasets']['0.50'];rows=[];missing=[];episode_rows=[];intervals=[]
 for grid,entry in sorted(selected.items()):
  path=Path(entry['file'])
  with h5py.File(path,'r') as f:
   meta=json.loads(f.attrs['metadata_json']);a=f['actions/tcp_pose_absolute'][:].astype(float);tcp=f['obs/ee_pose_base'][:].astype(float);op=f['obs/gripper_opening'][:].reshape(-1).astype(float);t=f['time/episode_s'][:].astype(float);at=f['time/action_start_s'][:].astype(float)
  stagefile=path.parent.parent/'expert_diagnostics'/f"batch_{meta['batch_id']:03d}"/f"env_{meta['env_id']:03d}"/'pick_insert_result.json'
  if not stagefile.exists():missing.append(str(stagefile));continue
  stages=json.loads(stagefile.read_text())['stages'];ends=np.cumsum([x['duration_s'] for x in stages]);names=[x['stage'] for x in stages];n=len(a)-1;dt=np.diff(at);times=at[:n]
  labels=np.array(names)[np.minimum(np.searchsorted(ends,times,side='right'),len(names)-1)]
  command=np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1)*1000/dt;cmdrot=rotation_speed(a[:,3:7],dt);cmdopen=np.abs(np.diff(a[:,7]))*1000/dt
  actual=np.linalg.norm(np.diff(tcp[:len(a),:3],axis=0),axis=1)*1000/np.diff(t[:len(a)]);actrot=rotation_speed(tcp[:len(a),3:7],np.diff(t[:len(a)]));actopen=np.abs(np.diff(op[:len(a)]))*1000/np.diff(t[:len(a)])
  quiet=(command<.1)&(cmdrot<.02)&(cmdopen<.1)
  slow=(actual<.2)&(actrot<.05)&(actopen<.2)
  exact=(np.abs(np.diff(a,axis=0)).max(axis=1)<1e-7)
  pure=quiet&slow
  episode_rows.append(dict(grid_id=grid,origin=entry['origin'],duration_s=float(t[-1]),command_quiet_s=float(dt[quiet].sum()),stationary_candidate_s=float(dt[pure].sum())))
  for stage in names:
   mask=labels==stage
   if not mask.any():continue
   for kind,q in [('command_quiet',quiet),('stationary_candidate',pure)]:
    for start,end,duration in runs(q&mask,dt):
     if duration>=.1-1e-6:intervals.append(dict(grid_id=grid,stage=stage,kind=kind,start_s=float(times[start]),duration_s=duration,tcp_net_displacement_mm=float(np.linalg.norm(tcp[end,:3]-tcp[start,:3])*1000)))
   spans=runs(quiet&mask,dt)
   row=dict(grid_id=grid,stage=stage,recorded_stage_duration_s=float(next(x['duration_s'] for x in stages if x['stage']==stage)),sampled_s=float(dt[mask].sum()),command_quiet_s=float(dt[mask&quiet].sum()),stationary_candidate_s=float(dt[mask&pure].sum()),exact_repeated_command_s=float(dt[mask&exact].sum()),longest_command_quiet_s=max([s[2] for s in spans],default=0.),command_step_mm_mean=float((command[mask]*dt[mask]).mean()),command_speed_mm_s_mean=float(command[mask].mean()),actual_speed_mm_s_mean=float(actual[mask].mean()),actual_speed_mm_s_p95=float(np.percentile(actual[mask],95)))
   for horizon in [4,8,15]:
    starts=[i for i in np.flatnonzero(mask) if i+horizon<=n and np.all(labels[i:i+horizon]==stage)]
    row[f'all_quiet_{horizon}_windows']=sum(bool(quiet[i:i+horizon].all()) for i in starts);row[f'eligible_{horizon}_windows']=len(starts)
   rows.append(row)
 groups={}
 for stage in dict.fromkeys(x['stage'] for x in rows):
  rr=[x for x in rows if x['stage']==stage];g=dict(episodes=len(rr))
  for key in ['recorded_stage_duration_s','command_quiet_s','stationary_candidate_s','exact_repeated_command_s','longest_command_quiet_s','command_step_mm_mean','command_speed_mm_s_mean','actual_speed_mm_s_mean','actual_speed_mm_s_p95']:
   v=[x[key] for x in rr];g[key]=dict(mean=float(np.mean(v)),p95=float(np.percentile(v,95)),max=float(np.max(v)))
  g['command_quiet_fraction']=sum(x['command_quiet_s'] for x in rr)/sum(x['sampled_s'] for x in rr)
  for h in [4,8,15]:g[f'all_quiet_{h}_window_fraction']=sum(x[f'all_quiet_{h}_windows'] for x in rr)/max(1,sum(x[f'eligible_{h}_windows'] for x in rr))
  groups[stage]=g
 out=ROOT/'outputs/reports/expert_pause_c0p50_20261118';out.mkdir(parents=True,exist_ok=True)
 result=dict(scope='All 289 selected 0.50mm demonstrations, both train and val; images untouched',episodes=len(episode_rows),missing_stage_reports=missing,thresholds=dict(command_translation_mm_s=.1,command_rotation_deg_s=.02,command_opening_mm_s=.1,actual_translation_mm_s=.2,actual_rotation_deg_s=.05,actual_opening_mm_s=.2),limitations=['Stationary candidate is kinematic evidence, not proof a hold is unnecessary.','30Hz finite differences cannot resolve subframe changes.','Command differences omit last action because no next command exists.','Stage labels from cumulative expert stage durations; boundary accuracy about one policy frame.'],stages=groups,episodes_summary=episode_rows,central=[x for x in rows if x['grid_id']=='r08_c08'])
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 for name,data in [('per_stage.csv',rows),('pause_intervals.csv',intervals)]:
  with (out/name).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 print(json.dumps(dict(episodes=len(episode_rows),missing=len(missing),stages=groups,central=result['central']),indent=2))
if __name__=='__main__':main()
