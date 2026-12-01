"""Separate initial RGB/state changes with fixed diffusion random draws."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import h5py,numpy as np,torch
from PIL import Image
from policies.inference import PolicyInference
from pose_repr import pose8_to_10

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--episode',type=Path,required=True);p.add_argument('--rollout_dir',type=Path,required=True);p.add_argument('--device',required=True);a=p.parse_args();torch.set_num_threads(1)
 policy=PolicyInference(a.checkpoint,a.device,seed=0);rng=policy.generator.get_state();status=json.loads((a.rollout_dir/'status.json').read_text())
 with h5py.File(a.episode,'r') as f:
  recorded_rgb=f['obs/images/rgb'][0];recorded_state=np.r_[f['obs/ee_pose_base'][0],f['obs/gripper_opening'][0]];truth=f['actions/tcp_pose_absolute'][0]
 rendered_rgb=np.array(Image.open(a.rollout_dir/'initial_render.png').convert('RGB'));rendered_state=np.array(status['initial_policy_state_pose8'][0]);predictions={}
 for name,rgb,state in [('recorded_rgb_recorded_state',recorded_rgb,recorded_state),('rendered_rgb_recorded_state',rendered_rgb,recorded_state),('recorded_rgb_rendered_state',recorded_rgb,rendered_state),('rendered_rgb_rendered_state',rendered_rgb,rendered_state)]:
  obs=dict(rgb=torch.from_numpy(np.stack([np.moveaxis(rgb,-1,0)]*2).copy()).float()[None]/255.,state=torch.from_numpy(pose8_to_10(np.stack([state,state]))[None]))
  policy.generator.set_state(rng);_,action=policy.predict(obs,allow_invalid=True);predictions[name]=dict(first_action=action[0,0].tolist(),xyz_error_mm=float(np.linalg.norm(action[0,0,:3]-truth[:3])*1000),opening_error_mm=float(abs(action[0,0,7]-truth[7])*1000))
 result=dict(rgb_mean_abs_pixel_difference=float(np.abs(recorded_rgb.astype(float)-rendered_rgb.astype(float)).mean()),initial_tcp_state_difference_mm=float(np.linalg.norm(recorded_state[:3]-rendered_state[:3])*1000),predictions=predictions)
 (a.rollout_dir/'initial_input_comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
