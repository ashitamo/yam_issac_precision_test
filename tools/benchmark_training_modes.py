"""Fixed-shape official-model training benchmark; no production run changes."""
import argparse,json,sys,time,copy,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 p=argparse.ArgumentParser();p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--device',default='cuda:1');p.add_argument('--samples',type=int,default=1024);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 import h5py,numpy as np,torch
 from torch.nn import functional as F
 from scipy.spatial.transform import Rotation
 from pose_repr import pose8_to_10
 from dataset_pose_v3 import PoseNormalizer
 from policies.models import build_policy
 from policies.inference import decode_absolute_actions
 from training_precision import configure_precision,autocast_training
 from train_policy import update_ema
 torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 coverage=json.loads((ROOT/'outputs/collection_completion_v4_20261114_001/coverage_manifest.json').read_text());episode=Path(coverage['datasets']['0.50']['r08_c08']['file'])
 with h5py.File(episode,'r') as f:
  actions=f['actions/tcp_pose_absolute'][:];poses=f['obs/ee_pose_base'][:];opening=f['obs/gripper_opening'][:];indices=np.linspace(1,len(actions)-16,128,dtype=int)
  rgb=np.stack([np.moveaxis(f['obs/images/rgb'][t-1:t+1],-1,1) for t in indices]);state=np.stack([pose8_to_10(np.concatenate([poses[t-1:t+1],opening[t-1:t+1]],axis=1)) for t in indices]);targets=np.stack([pose8_to_10(actions[t:t+16]) for t in indices])
 images=F.interpolate(torch.from_numpy(rgb.copy()).float().reshape(-1,3,360,640)/255.,size=(180,320),mode='bilinear',align_corners=False).reshape(128,2,3,180,320).to(a.device)
 result={'state':'running','device':a.device,'fixed_examples_per_case':a.samples,'scope':'GPU-resident real recorded samples; includes backward, gradient guards, AdamW and DP EMA; excludes I/O, validation and checkpoint writes','cases':[]}
 def save():(a.output_dir/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 for algorithm in ('act','dp'):
  cp=ROOT/'outputs/batch8_rollout_v4_c0p50_seed0_20261114_001'/algorithm/'checkpoints/epoch_100.pt';checkpoint=torch.load(cp,map_location='cpu',weights_only=False);cfg=checkpoint['config'];normalizer=PoseNormalizer(checkpoint['normalization'],cfg['training']['normalization'])
  states=torch.from_numpy(normalizer.transform(state,'state')).to(a.device);acts=torch.from_numpy(normalizer.transform(targets,'action')).to(a.device)
  prediction_reference=None
  for precision in ('fp32','tf32','bf16'):
   for size in (8,32,64):
    torch.manual_seed(0);configure_precision(precision,a.device)
    model=build_policy(dict(cfg['model'],backbone_weights='none',fp32_action_head=precision=='bf16')).to(a.device);model.load_state_dict(checkpoint['model']);model.to(a.device).eval()
    if size==8:
     with torch.no_grad(),autocast_training(precision,a.device):pred=model.predict({'rgb':images[:8],'state':states[:8]},generator=torch.Generator(device=a.device).manual_seed(123))
     _,decoded=decode_absolute_actions(pred.float(),normalizer,.093961)
     if precision=='fp32':prediction_reference=decoded
     fidelity={'max_xyz_difference_m':float(np.max(np.linalg.norm(decoded[:,:,:3]-prediction_reference[:,:,:3],axis=-1))),'max_rotation_difference_deg':float(np.max((Rotation.from_quat(decoded[:,:,3:7].reshape(-1,4)).inv()*Rotation.from_quat(prediction_reference[:,:,3:7].reshape(-1,4))).magnitude())*180/np.pi)}
    model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['training']['learning_rate'],weight_decay=cfg['training']['weight_decay']);ema=copy.deepcopy(model).eval().requires_grad_(False) if cfg['training']['ema_decay'] else None
    def step(index):
     start=(index*size)%128
     batch={'observations':{'rgb':images[start:start+size],'state':states[start:start+size]},'actions':acts[start:start+size],'action_valid':torch.ones(size,16,device=a.device,dtype=torch.bool),'is_pad':torch.zeros(size,16,device=a.device,dtype=torch.bool)}
     optimizer.zero_grad(set_to_none=True)
     with autocast_training(precision,a.device):values=model.loss(batch)
     if not torch.isfinite(values['loss']):raise ValueError('Nonfinite loss')
     values['loss'].backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
     if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
     optimizer.step()
     if ema is not None:update_ema(ema,model,cfg['training']['ema_decay'])
     return {k:float(v.detach()) for k,v in values.items()}
    try:
     for i in range(3):step(i)
     torch.cuda.synchronize(a.device);torch.cuda.reset_peak_memory_stats(a.device);start=time.perf_counter()
     for i in range(a.samples//size):last=step(i)
     torch.cuda.synchronize(a.device);seconds=time.perf_counter()-start
     row={'algorithm':algorithm,'precision':precision,'batch_size':size,'seconds':seconds,'samples_per_second':a.samples/seconds,'peak_allocated_MiB':torch.cuda.max_memory_allocated(a.device)/1024**2,'last_metrics':last,'numerical_fidelity':fidelity,'state':'completed'}
    except torch.cuda.OutOfMemoryError as e:row={'algorithm':algorithm,'precision':precision,'batch_size':size,'state':'oom','error':str(e)}
    result['cases'].append(row);save();print(json.dumps(row),flush=True)
    del model,optimizer,ema;torch.cuda.empty_cache()
  del checkpoint,states,acts;torch.cuda.empty_cache()
 result['state']='completed';save()
if __name__=='__main__':main()
