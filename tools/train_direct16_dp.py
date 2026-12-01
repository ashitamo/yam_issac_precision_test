"""Official DP scratch training on16 held-start demonstrations; bounded18000 updates."""
import sys,json,time,copy,hashlib,subprocess,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch,h5py
from torch.utils.data import DataLoader,RandomSampler
from dataset_state_v4 import StateDataset,StateNormalizer
from training_image_cache import build_episode,load_cache,SCHEMA
from policies.models import build_policy
from policies.inference import prepare_batch,action_prediction_loss
from train_policy import learning_rate_factor,update_ema,checkpoint_save,atomic_json,collection_metadata
from training_precision import configure_precision
from grid_splits import digest
DATA=ROOT/'data/c0p50_grasped_direct_grid16_20261118'
OUT=ROOT/'outputs/c0p50_DP_seed0_20261118_direct16/train18000'
CACHE=ROOT/'data/training_cache/c0p50_direct16_rgb320x180_20261118'

def main():
 OUT.mkdir(parents=True,exist_ok=False);started=time.time();status=dict(state='preparing',algorithm='dp',run_kind='scratch_direct16_18000_no_validation',global_step=0,planned_steps=18000,train_positions=16,val_positions=0,device='cuda:0')
 atomic_json(OUT/'status.json',status)
 try:
  torch.set_num_threads(1)
  gate=ROOT/'outputs/reports/direct16_setup_review_20261118/replay/status.json'
  status['state']='waiting_for_data_replay';atomic_json(OUT/'status.json',status)
  while True:
   proof=json.loads(gate.read_text()) if gate.exists() else {}
   if proof.get('state')=='error':raise RuntimeError(proof.get('error'))
   if proof.get('state')=='completed':
    if len(proof.get('rows',[]))!=16 or not all(r['task_success'] and r['source_unchanged'] for r in proof['rows']):raise RuntimeError('Require16/16 unchanged-source successful replays')
    break
   time.sleep(5)
  config=json.loads((ROOT/'configs/dp_state22_c0p50_b8.json').read_text());config['model']['image_size']=[180,320]
  options=config['training'];options.update(batch_size=8,budget_type='optimizer_updates',planned_optimizer_steps=18000,num_workers=2,seed=0,rollout_enabled=False,rollout_device='cuda:1',rollout_execution_horizon=8,image_cache_dir=str(CACHE),wandb_project='c0p50_DP_seed0_20261118',wandb_group='direct16_scratch18000',wandb_run_name='seed0_train_direct16_18000',wandb_rollout_run_name='seed0_rollout_direct16_seen9',warmup_steps=500)
  for k in ['epochs','evaluation_every_epochs','rollout_grid_ids','rollout_video_grid_ids']:options.pop(k,None)
  config['experiment']=dict(task='initialized central held peg; no grasp',start_mode='grasped_center',training='random model initialization except ImageNet ResNet18',sampling='uniform replacement',validation='none;9 training-position rollouts')
  data=StateDataset([DATA],split='train',clearance_mm=.5,observation_horizon=2,action_horizon=16,stride=1,require_full_coverage=False,action_alignment='official_dp')
  if len(data.episodes)!=16:raise ValueError('Expected16 successful training demonstrations')
  metadata=collection_metadata(data.episodes[0].path)
  if metadata.get('expert_profile')!='grasped_direct_v4':raise ValueError('Wrong collection environment')
  # Independent derived cache; no old camera images or old policy weights are used.
  CACHE.mkdir(parents=True,exist_ok=True)
  if not (CACHE/'manifest.json').exists():
   entries={}
   with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
    futures=[pool.submit(build_episode,e.path,CACHE) for e in data.episodes]
    for future in concurrent.futures.as_completed(futures):
     row=future.result();entries[row['source']]=row;status.update(cache_completed=len(entries),cache_total=16);atomic_json(OUT/'status.json',status)
   atomic_json(CACHE/'manifest.json',dict(schema=SCHEMA,state='completed',selection=str(DATA/'manifest.json'),clearance_mm=.5,image_wh=[320,180],dtype='float32',preprocessing='CPU bilinear lossless float32',episodes=entries))
  data.raw.image_cache_paths,data.image_cache_manifest_sha256=load_cache(CACHE,data.episodes)
  normalizer=StateNormalizer.fit(data);data.normalizer=normalizer;normalizer.save(OUT/'normalization.json')
  atomic_json(OUT/'config.json',config);atomic_json(OUT/'data_audit.json',dict(train=data.audit,val={'available_positions':0,'scope':'not_evaluated'},cache_manifest_sha256=data.image_cache_manifest_sha256))
  # Verify cache/current-state interface before starting GPU training.
  item=data[0]
  if item['observations']['state'].shape!=(2,22) or item['actions'].shape!=(16,10):raise ValueError('Wrong observation/action interface')
  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'dataset_state_v4.py',ROOT/'dataset_pose_v3.py',ROOT/'policies/models.py',ROOT/'expert_grasped_start.py',ROOT/'evaluate_policy.py',ROOT/'training_motion_probe.py']}
  atomic_json(OUT/'source_hashes.json',sources)
  device='cuda:0';torch.cuda.set_device(device);torch.manual_seed(0);np.random.seed(0);configure_precision('tf32',device);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
  model=build_policy(config['model']).to(device);model.training_precision='tf32';ema=copy.deepcopy(model).eval().requires_grad_(False)
  optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-6);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:learning_rate_factor(s,18000,500))
  loader=DataLoader(data,batch_size=8,sampler=RandomSampler(data,replacement=True,num_samples=144000,generator=torch.Generator().manual_seed(0)),num_workers=2,persistent_workers=True,pin_memory=True,generator=torch.Generator().manual_seed(0))
  from torch.utils.data import Subset
  from training_motion_probe import motion_probe
  fixed=[];offset=0
  for episode in data.episodes:
   fixed.extend(offset+min(episode.transitions-1,int(f*episode.transitions)) for f in [0,.2,.4,.6,.8]);offset+=episode.transitions
  probe_loader=DataLoader(Subset(data,fixed),batch_size=8,num_workers=0)
  (OUT/'train_probes').mkdir();atomic_json(OUT/'fixed_train_probe.json',{'scope':'Train only','indices':fixed,'seed':123})
  status.update(state='training',train_windows=len(data),preparation_seconds=time.time()-started);atomic_json(OUT/'status.json',status)
  with (OUT/'metrics.jsonl').open('a') as stream:
   def log(step,**kw):stream.write(json.dumps(dict(kind='train',global_step=step,unix_s=time.time(),**kw))+'\n');stream.flush()
   observer=subprocess.Popen([str(ROOT/'tools/python_lab21.sh'),str(ROOT/'tools/wandb_metrics.py'),'--run_dirs',str(OUT),'--watch'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=(OUT.parent/'wandb.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
   for step,batch in enumerate(loader,1):
    model.train();batch=prepare_batch(batch,device,[180,320]);optimizer.zero_grad(set_to_none=True);values=model.loss(batch)
    if not torch.isfinite(values['loss']):raise ValueError('Nonfinite training loss')
    values['loss'].backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
    optimizer.step();scheduler.step();update_ema(ema,model,.995)
    if step%20==0:
     log(step,loss=float(values['loss'].detach()),learning_rate=optimizer.param_groups[0]['lr'],gradient_norm=float(norm));status.update(global_step=step,elapsed_s=time.time()-started);atomic_json(OUT/'status.json',status)
    if step%5000==0 or step==18000:
     metrics=motion_probe(ema,probe_loader,normalizer,device)
     atomic_json(OUT/f'train_probes/step_{step:06d}.json',dict(global_step=step,**metrics))
     log(step,action_loss=metrics['normalized_action_l1'])
     checkpoint_save(OUT/f'checkpoints/step_{step:06d}.pt',dict(schema='yam_policy_checkpoint_v1',config=config,model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),normalization=normalizer.stats,global_step=step,next_epoch=0,next_batch=0,collection_metadata=metadata,run_kind=status['run_kind'],initialization_checkpoint=None,training_source_sha256=sources,data_signature=digest(data.audit)))
  status.update(state='completed',global_step=18000,elapsed_s=time.time()-started,checkpoint=str(OUT/'checkpoints/step_018000.pt'));atomic_json(OUT/'status.json',status)
 except BaseException as e:
  status.update(state='error',error=repr(e));atomic_json(OUT/'status.json',status);raise
if __name__=='__main__':main()
