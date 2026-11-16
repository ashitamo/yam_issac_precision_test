"""Offline teacher-forcing action audit on one immutable recorded episode."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--episode',type=Path,required=True);p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--device',default='cuda:1');p.add_argument('--samples',type=int,default=64);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 import h5py,numpy as np,torch
 from scipy.spatial.transform import Rotation
 from policies.inference import PolicyInference
 from pose_repr import pose8_to_10
 policy=PolicyInference(a.checkpoint,a.device);rows=[]
 with h5py.File(a.episode,'r') as f:
  meta=json.loads(f.attrs['metadata_json']);actions=f['actions/tcp_pose_absolute'][:];poses=f['obs/ee_pose_base'][:];opening=f['obs/gripper_opening'][:];times=f['time/episode_s'][:]
  indices=sorted(set(list(range(min(16,len(actions))))+np.linspace(0,len(actions)-1,a.samples,dtype=int).tolist()))
  for t in indices:
   lo=max(0,t-1);rgb=f['obs/images/rgb'][lo:t+1];state=pose8_to_10(np.concatenate([poses[lo:t+1],opening[lo:t+1]],axis=1))
   if len(rgb)==1:rgb=np.repeat(rgb,2,axis=0);state=np.repeat(state,2,axis=0)
   obs={'rgb':torch.from_numpy(np.moveaxis(rgb,-1,1).copy()).float()[None]/255.,'state':torch.from_numpy(state[None])}
   _,pred=policy.predict(obs,allow_invalid=True);pred=pred[0]
   if not np.isfinite(pred).all():rows.append({'t':int(t),'invalid':True});continue
   n=min(len(pred),len(actions)-t);reference=actions[t:t+n];err=np.linalg.norm(pred[:n,:3]-reference[:,:3],axis=1)
   rotation=(Rotation.from_quat(pred[:n,3:7]).inv()*Rotation.from_quat(reference[:,3:7])).magnitude()*180/np.pi
   normalized=policy.normalizer.transform(state,'state')
   rows.append({'t':int(t),'time_s':float(times[t]),'first_xyz_error_m':float(err[0]),'chunk_xyz_mean_m':float(err.mean()),'rotation_mean_deg':float(rotation.mean()),'first_opening_error_m':float(abs(pred[0,7]-reference[0,7])),'max_normalized_state':float(abs(normalized).max()),'predicted_first':pred[0].tolist(),'recorded_first':reference[0].tolist(),'measured_tcp':poses[t].tolist()})
 valid=[x for x in rows if not x.get('invalid')]
 result={'checkpoint':str(a.checkpoint),'episode':str(a.episode),'grid_id':meta['grid_id'],'algorithm':policy.config['model']['algorithm'],'sampled_windows':len(rows),'invalid':len(rows)-len(valid),'median_first_xyz_error_m':float(np.median([x['first_xyz_error_m'] for x in valid])),'p95_first_xyz_error_m':float(np.percentile([x['first_xyz_error_m'] for x in valid],95)),'rows':rows,'state_std':policy.normalizer.stats['state']['std'],'action_std':policy.normalizer.stats['action']['std']}
 (a.output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('rows','state_std','action_std')}))
if __name__=='__main__':main()
