"""Full Train-set teacher-forced action audit by expert stage; no training changes."""
import sys,json,time,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch,h5py
from scipy.spatial.transform import Rotation
from dataset_state_v4 import StateDataset
from policies.inference import PolicyInference
from pose_repr import pose10_to_8

def main():
 out=ROOT/'outputs/reports/fast16_analysis_20261118';out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
 checkpoint=ROOT/'outputs/c0p50_DP_seed0_20261118_fast16/train60000/checkpoints/step_060000.pt';policy=PolicyInference(checkpoint,'cuda:0',seed=123);config=policy.config
 data=StateDataset([ROOT/'data/c0p50_grasped_center_fast_grid16_20261118'],split='train',clearance_mm=.5,observation_horizon=2,action_horizon=16,stride=1,require_full_coverage=False,action_alignment='official_dp',image_cache_dir=config['training']['image_cache_dir'])
 labels={}
 for i,e in enumerate(data.episodes):
  with h5py.File(e.path) as f:meta=json.loads(f.attrs['metadata_json']);times=f['time/action_start_s'][:]
  stagefile=e.path.parent.parent/'expert_diagnostics'/f"batch_{meta['batch_id']:03d}"/f"env_{meta['env_id']:03d}"/'pick_insert_result.json';stages=json.loads(stagefile.read_text())['stages'];ends=np.cumsum([s['duration_s'] for s in stages]);labels[i]=np.array([s['stage'] for s in stages])[np.minimum(np.searchsorted(ends,times,side='right'),len(stages)-1)]
 rows=[];started=time.time()
 for start in range(0,len(data),32):
  items=[data[i] for i in range(start,min(start+32,len(data)))];observations={k:torch.stack([x['observations'][k] for x in items]) for k in ['rgb','state']}
  requested,_=policy.predict(observations,allow_invalid=True)
  for item,prediction in zip(items,requested):
   ei=int(item['episode_index']);t=int(item['transition_index']);stage=str(labels[ei][t]);row=dict(grid_id=data.episodes[ei].grid_id,transition=t,stage=stage,invalid=not bool(np.isfinite(prediction).all()))
   if not row['invalid']:
    target=pose10_to_8(item['actions'][1:9].numpy());valid=item['action_valid'][1:9].numpy();p=prediction[:8][valid];target=target[valid];xyz=np.linalg.norm(p[:,:3]-target[:,:3],axis=1)*1000;xy=np.linalg.norm(p[:,:2]-target[:,:2],axis=1)*1000;z=np.abs(p[:,2]-target[:,2])*1000;rot=(Rotation.from_quat(p[:,3:7]).inv()*Rotation.from_quat(target[:,3:7])).magnitude()*180/np.pi;opening=np.abs(p[:,7]-target[:,7])*1000
    row.update(first_xy_mm=float(xy[0]),first_z_mm=float(z[0]),executed8_xy_mm=float(xy.mean()),executed8_z_mm=float(z.mean()),first_xyz_mm=float(xyz[0]),executed8_xyz_mm=float(xyz.mean()),first_rotation_deg=float(rot[0]),executed8_rotation_deg=float(rot.mean()),first_gripper_mm=float(opening[0]),executed8_gripper_mm=float(opening.mean()))
   rows.append(row)
  if start%320==0:print(f'Audited {len(rows)}/{len(data)}',flush=True)
 def summary(rr):
  ok=[r for r in rr if not r['invalid']];d=dict(windows=len(rr),invalid=len(rr)-len(ok))
  for key in ['first_xy_mm','first_z_mm','executed8_xy_mm','executed8_z_mm','first_xyz_mm','executed8_xyz_mm','first_rotation_deg','executed8_rotation_deg','first_gripper_mm','executed8_gripper_mm']:
   a=[r[key] for r in ok];d[key]=dict(mean=float(np.mean(a)),p95=float(np.percentile(a,95)),max=float(np.max(a))) if a else None
  return d
 report=dict(scope='All3684 Train windows;teacher-forced raw SI input;decoded un-clipped requested actions;8-action execution chunk;single diagnostic seed123;not closed-loop errors or validation',checkpoint=str(checkpoint),all=summary(rows),stages={s:summary([r for r in rows if r['stage']==s]) for s in ['transfer','align','insert','release']},grids={g:summary([r for r in rows if r['grid_id']==g]) for g in sorted({r['grid_id'] for r in rows})},seconds=time.time()-started)
 (out/'stage_action_errors.json').write_text(json.dumps(report,indent=2)+'\n')
 with (out/'per_window_action_errors.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(next(r for r in rows if not r['invalid'])));writer.writeheader();writer.writerows(rows)
 print(json.dumps(report['stages'],indent=2),flush=True)
if __name__=='__main__':main()
