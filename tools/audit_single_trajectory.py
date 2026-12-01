"""Per-stage teacher-forced physical action errors for a one-trajectory diagnostic."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
import h5py,numpy as np,torch
from scipy.spatial.transform import Rotation
from policies.inference import PolicyInference
from train_single_trajectory import make_dataset

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--device',required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(1);policy=PolicyInference(a.checkpoint,a.device,seed=123);data,metadata=make_dataset(policy.config);data.normalizer=None;episode=data.episodes[0];worker=episode.path.parent.parent
 with h5py.File(episode.path,'r') as source:env_id=json.loads(source.attrs['metadata_json'])['env_id']
 stagefile=worker/'expert_diagnostics/batch_000'/f'env_{env_id:03d}'/'pick_insert_result.json'
 stages=json.loads(stagefile.read_text())['stages'];ends=np.cumsum([s['duration_s'] for s in stages]);names=[s['stage'] for s in stages]
 with h5py.File(episode.path,'r') as f:truth=f['actions/tcp_pose_absolute'][:];times=f['time/episode_s'][:-1]
 rows=[];started=time.perf_counter()
 for start in range(0,len(data),32):
  indices=list(range(start,min(start+32,len(data))));items=[data[t] for t in indices]
  observations={k:torch.stack([x['observations'][k] for x in items]) for k in ('rgb','state')}
  _,prediction=policy.predict(observations,allow_invalid=True)
  for t,pred in zip(indices,prediction):
   stage=names[min(int(np.searchsorted(ends,times[t],side='right')),len(names)-1)]
   row=dict(t=t,time_s=float(times[t]),stage=stage,invalid=not bool(np.isfinite(pred).all()))
   if not row['invalid']:
    n=min(4,len(pred),len(truth)-t);target=truth[t:t+n];xyz=np.linalg.norm(pred[:n,:3]-target[:,:3],axis=1)*1000;rot=(Rotation.from_quat(pred[:n,3:7]).inv()*Rotation.from_quat(target[:,3:7])).magnitude()*180/np.pi;opening=np.abs(pred[:n,7]-target[:,7])*1000
    row.update(first_xyz_mm=float(xyz[0]),executed4_xyz_mean_mm=float(xyz.mean()),first_rotation_deg=float(rot[0]),first_opening_mm=float(opening[0]),predicted_first=pred[0].tolist(),recorded_first=truth[t].tolist())
   rows.append(row)
 def summarize(values):
  valid=[v for v in values if not v['invalid']];result=dict(windows=len(values),invalid=len(values)-len(valid))
  for key in ('first_xyz_mm','executed4_xyz_mean_mm','first_rotation_deg','first_opening_mm'):
   a=np.array([v[key] for v in valid]);result[key]=dict(mean=float(a.mean()),p95=float(np.percentile(a,95)),max=float(a.max())) if len(a) else None
  return result
 result=dict(scope='Teacher-forced reconstruction on the sole TRAIN trajectory, not validation; first/current and executed4 actions',checkpoint=str(a.checkpoint.resolve()),algorithm=policy.config['model']['algorithm'],episode=str(episode.path),normalization='physical',all=summarize(rows),stages={name:summarize([r for r in rows if r['stage']==name]) for name in names if any(r['stage']==name for r in rows)},rows=rows,seconds=time.perf_counter()-started)
 (a.output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('rows',)}),flush=True)
if __name__=='__main__':main()
