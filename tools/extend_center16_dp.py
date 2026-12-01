"""Continue the center16 DP run to30000 total updates, retaining Adam and EMA."""
import sys,json,copy,time,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.utils.data import DataLoader,RandomSampler,Subset
from dataset_state_v4 import StateDataset,StateNormalizer
from policies.models import build_policy
from policies.inference import prepare_batch,action_prediction_loss
from train_policy import learning_rate_factor,update_ema,checkpoint_save,atomic_json
from training_precision import configure_precision
from grid_splits import digest
SOURCE=ROOT/'outputs/c0p50_DP_seed0_20261118_center16/train/checkpoints/step_003000.pt'
OUT=ROOT/'outputs/c0p50_DP_seed0_20261118_center16/extend30000'
DATA=ROOT/'data/c0p50_grasped_center_grid16_20261118'

def main():
 OUT.mkdir(parents=True,exist_ok=False);started=time.time();status=dict(state='preparing',algorithm='dp',run_kind='continued_center16_to30000',global_step=3000,planned_steps=30000,additional_updates=27000,train_positions=16,val_positions=0,device='cuda:1')
 atomic_json(OUT/'status.json',status)
 (OUT/'train_probes').mkdir()
 try:
  torch.set_num_threads(1);state=torch.load(SOURCE,map_location='cpu',weights_only=False)
  if state['global_step']!=3000 or state['collection_metadata']['expert_profile']!='grasped_center_v2':raise ValueError('Wrong continuation checkpoint')
  config=copy.deepcopy(state['config']);options=config['training'];options.update(planned_optimizer_steps=30000,additional_optimizer_steps=27000,wandb_group='center16_continue30000',wandb_run_name='seed0_train_extend30000',wandb_rollout_run_name='seed0_rollout_seen9_extend30000',lr_schedule_restart_at=3000,lr_schedule_duration=27000,warmup_steps=500)
  config['experiment'].update(training='continue raw model,Adam moments and EMA from center16 step3000',rng_restart=True,validation='none;fixed Train probe and9 training-position rollouts')
  model_config=dict(config['model'],backbone_weights='none')
  normalizer=StateNormalizer(state['normalization']);data=StateDataset([DATA],split='train',clearance_mm=.5,observation_horizon=2,action_horizon=16,stride=1,require_full_coverage=False,action_alignment='official_dp',image_cache_dir=options['image_cache_dir'],normalizer=normalizer)
  if digest(data.audit)!=state['data_signature']:raise ValueError('Training dataset changed')
  atomic_json(OUT/'config.json',config);normalizer.save(OUT/'normalization.json');atomic_json(OUT/'data_audit.json',dict(train=data.audit,val={'available_positions':0,'scope':'not_evaluated'}))
  fixed=[];start=0
  for e in data.episodes:
   fixed.extend(start+min(e.transitions-1,int(f*e.transitions)) for f in [0,.2,.4,.6,.8]);start+=e.transitions
  atomic_json(OUT/'fixed_train_probe.json',dict(scope='80 fixed Train windows;not validation',indices=fixed,seed=123))
  probe_loader=DataLoader(Subset(data,fixed),batch_size=8,num_workers=0)
  device='cuda:1';torch.cuda.set_device(device);torch.manual_seed(0);np.random.seed(0);configure_precision('tf32',device);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
  model=build_policy(model_config).to(device);model.load_state_dict(state['model']);model.to(device);model.training_precision='tf32'
  ema=copy.deepcopy(model).eval().requires_grad_(False);ema.load_state_dict(state['ema']);ema.to(device)
  optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-6);optimizer.load_state_dict(state['optimizer'])
  for group in optimizer.param_groups:group['lr']=1e-4;group['initial_lr']=1e-4
  scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:learning_rate_factor(s,27000,500))
  # Recreate and advance the original uniform sampling stream, not the learning-rate state.
  sampler=RandomSampler(data,replacement=True,num_samples=30000*8,generator=torch.Generator().manual_seed(0));indices=list(iter(sampler))[3000*8:]
  loader=DataLoader(data,batch_size=8,sampler=indices,num_workers=2,persistent_workers=True,pin_memory=True,generator=torch.Generator().manual_seed(0))
  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'dataset_state_v4.py',ROOT/'policies/models.py',ROOT/'evaluate_policy.py',ROOT/'expert_grasped_start.py']};atomic_json(OUT/'source_hashes.json',sources)
  del state
  with (OUT/'metrics.jsonl').open('a') as stream:
   def log(step,**kw):stream.write(json.dumps(dict(kind='train',global_step=step,unix_s=time.time(),**kw))+'\n');stream.flush()
   def probe(step):
    values=[]
    for batch in probe_loader:
     prepared=prepare_batch(batch,device,[180,320])
     with torch.no_grad():values.append(float(action_prediction_loss(ema,prepared,seed=123,max_samples=8)))
    log(step,action_loss=float(np.mean(values)));atomic_json(OUT/f'train_probes/step_{step:06d}.json',dict(global_step=step,scope='fixed80 Train windows',normalized_action_l1=float(np.mean(values))))
   probe(3000);status.update(state='training',train_windows=len(data));atomic_json(OUT/'status.json',status)
   subprocess.Popen([str(ROOT/'tools/python_lab21.sh'),str(ROOT/'tools/wandb_metrics.py'),'--run_dirs',str(OUT),'--watch'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=(OUT/'wandb.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
   for step,batch in enumerate(loader,3001):
    model.train();batch=prepare_batch(batch,device,[180,320]);optimizer.zero_grad(set_to_none=True);values=model.loss(batch)
    if not torch.isfinite(values['loss']):raise ValueError('Nonfinite loss')
    values['loss'].backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
    optimizer.step();scheduler.step();update_ema(ema,model,.995)
    if step%20==0:
     log(step,loss=float(values['loss'].detach()),learning_rate=optimizer.param_groups[0]['lr'],gradient_norm=float(norm));status.update(global_step=step,elapsed_s=time.time()-started);atomic_json(OUT/'status.json',status)
    if step%5000==0:
     probe(step)
     checkpoint_save(OUT/f'checkpoints/step_{step:06d}.pt',dict(schema='yam_policy_checkpoint_v1',config=config,model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),normalization=normalizer.stats,global_step=step,next_epoch=0,next_batch=0,collection_metadata=__import__('train_policy').collection_metadata(data.episodes[0].path),run_kind=status['run_kind'],initialization_checkpoint=str(SOURCE),training_source_sha256=sources,data_signature=digest(data.audit)))
   status.update(state='completed',global_step=30000,elapsed_s=time.time()-started,checkpoint=str(OUT/'checkpoints/step_030000.pt'));atomic_json(OUT/'status.json',status)
 except BaseException as e:
  status.update(state='error',error=repr(e));atomic_json(OUT/'status.json',status);raise
if __name__=='__main__':main()
