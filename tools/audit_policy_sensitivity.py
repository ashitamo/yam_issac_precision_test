"""Fixed-image action sensitivity to small measured TCP orientation perturbations."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--episode',type=Path,required=True)
 p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--device',default='cuda:1')
 p.add_argument('--steps',type=int,nargs='+',default=[60,90,120,180,240])
 a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 import h5py,numpy as np,torch
 from scipy.spatial.transform import Rotation
 from policies.inference import PolicyInference
 from pose_repr import pose8_to_10
 model=PolicyInference(a.checkpoint,a.device);rows=[]
 with h5py.File(a.episode,'r') as f:
  for t in a.steps:
   if not 1<=t<len(f['actions/tcp_pose_absolute']):raise ValueError('Step outside episode')
   raw=np.concatenate([f['obs/ee_pose_base'][t-1:t+1],f['obs/gripper_opening'][t-1:t+1]],axis=1)
   rgb=torch.from_numpy(np.moveaxis(f['obs/images/rgb'][t-1:t+1],-1,1).copy()).float()[None]/255.
   baseline=None
   for axis,angle in [('x',0),('x',.01),('y',.01),('z',.01),('x',.05),('y',.05)]:
    state=raw.copy();state[:,3:7]=(Rotation.from_euler(axis,angle,degrees=True)*Rotation.from_quat(raw[:,3:7])).as_quat()
    # Hold diffusion random draws fixed across all perturbations.
    model.generator.manual_seed(123)
    _,pred=model.predict({'rgb':rgb,'state':torch.from_numpy(pose8_to_10(state))[None]});action=pred[0,0]
    if baseline is None:baseline=action
    rows.append(dict(step=t,axis=axis,angle_deg=angle,first_action_xyz_change_m=float(np.linalg.norm(action[:3]-baseline[:3])),max_normalized_state=float(abs(model.normalizer.transform(pose8_to_10(state),'state')).max())))
 result=dict(checkpoint=str(a.checkpoint.resolve()),episode=str(a.episode.resolve()),algorithm=model.config['model']['algorithm'],scope='input sensitivity only, not rollout success or measurement-noise calibration',rows=rows)
 (a.output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
