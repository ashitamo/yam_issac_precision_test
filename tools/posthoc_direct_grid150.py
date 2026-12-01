"""Durable all-checkpoint full-grid evaluation and full-Val reconstruction audit."""
import sys,json,time,hashlib,argparse,copy,subprocess,fcntl,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.run_policy_rollouts import read,save,sha
OUT=ROOT/'outputs/direct_grid150_posthoc_20261119'
TAGS=['c0p50','c1p00']

def inventory():
 import torch
 jobs=[];aliases={}
 for tag in TAGS:
  run=ROOT/'outputs/direct_grid150_20261118'/tag/'train';status=read(run/'status.json')
  if status.get('state')!='completed' or status['epochs_completed']!=150:raise ValueError('Training incomplete')
  events=[json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()];epochs={e['epoch']:e for e in events if e.get('kind')=='epoch_train'};steps_per_epoch=status['global_step']//150
  by_step={}
  for path in sorted((run/'checkpoints').glob('epoch_*.pt')):
   epoch=int(path.stem.split('_')[1]);state=torch.load(path,map_location='cpu',weights_only=False);step=state['global_step'];assert step==steps_per_epoch*epoch
   tr=[e['action_loss'] for e in events if e.get('kind')=='train' and (epoch-1)*steps_per_epoch<e['global_step']<=step and 'action_loss'in e]
   if not tr:raise ValueError('Missing recorded Train action_loss')
   job=dict(tag=tag,epoch=epoch,global_step=step,checkpoint=str(path),checkpoint_sha256=sha(path),train_dir=str(run),train_loss=epochs[epoch]['loss'],train_action_loss=sum(tr)/len(tr),train_action_batches=len(tr),train_action_scope='mean of recorded batch monitors in this epoch;not all Train windows')
   jobs.append(job);by_step[step]=job;print(tag,epoch,step,flush=True);del state
  for name in ['latest.pt','best_subset.pt']:
   path=run/'checkpoints'/name
   if not path.exists():continue
   a=torch.load(path,map_location='cpu',weights_only=False);match=by_step.get(a['global_step'])
   if match is None:raise ValueError('Alias step lacks canonical epoch checkpoint')
   b=torch.load(match['checkpoint'],map_location='cpu',weights_only=False)
   for field in ['model','ema']:
    if set(a[field])!=set(b[field]) or any(not torch.equal(a[field][k],b[field][k]) for k in a[field]):raise ValueError('Alias differs from same-step canonical weights')
   if a['normalization']!=b['normalization'] or a['config']!=b['config']:raise ValueError('Alias interface differs')
   aliases[str(path)]=dict(canonical_checkpoint=match['checkpoint'],epoch=match['epoch'],global_step=a['global_step'],proof='all raw-model and EMA tensors,normalization and config equal')
   del a,b
 jobs.sort(key=lambda j:(j['epoch']!=150,j['epoch'],j['tag']))
 save(OUT/'inventory.json',dict(jobs=jobs,aliases=aliases,unique_checkpoints=len(jobs),positions_per_checkpoint=289,total_episodes=len(jobs)*289))
 print('Inventory complete',len(jobs),flush=True)

def wait_inventory():
 while not (OUT/'inventory.json').exists():
  if (OUT/'inventory_error.json').exists():raise RuntimeError(read(OUT/'inventory_error.json'))
  time.sleep(3)
 return read(OUT/'inventory.json')['jobs']

def full_validation():
 import torch
 from torch.utils.data import DataLoader
 from dataset_state_v4 import StateDataset,StateNormalizer
 from policies.models import build_policy
 from train_policy import validate
 from training_precision import configure_precision
 torch.set_num_threads(1);device=torch.device('cuda:0');torch.cuda.set_device(device);configure_precision('tf32',device)
 datasets={}
 for job in wait_inventory():
  dest=OUT/job['tag']/f"epoch_{job['epoch']:03d}"/'validation.json'
  if read(dest).get('state')=='completed':continue
  save(OUT/'validation_status.json',dict(state='running',tag=job['tag'],epoch=job['epoch'],batch_size=32))
  state=torch.load(job['checkpoint'],map_location='cpu',weights_only=False);config=state['config'];normalizer=StateNormalizer(state['normalization']);tag=job['tag'];clearance=.5 if tag=='c0p50' else 1.
  if tag not in datasets:
   dataset=StateDataset([ROOT/f'data/direct_grid_c0p50_c1p00_20261118/dataset_{tag}'],split='val',clearance_mm=clearance,observation_horizon=2,action_horizon=16,stride=1,action_alignment='official_dp',image_cache_dir=config['training']['image_cache_dir'],normalizer=normalizer)
   if len(dataset.episodes)!=144:raise ValueError('Expected full144 Val positions')
   datasets[tag]=dataset
  dataset=datasets[tag];dataset.normalizer=normalizer
  model=build_policy(dict(config['model'],backbone_weights='none')).to(device);model.load_state_dict(state['ema'] if state.get('ema') is not None else state['model']);model.to(device);model.training_precision='tf32';model.action_loss_monitor=True
  del state
  loader=DataLoader(dataset,batch_size=32,shuffle=False,num_workers=2,pin_memory=True,persistent_workers=False);started=time.time();result=validate(model,loader,device,[180,320],seed=0)
  if not result['complete'] or result['samples']!=len(dataset):raise RuntimeError('Incomplete full validation')
  save(dest,dict(state='completed',epoch=job['epoch'],global_step=job['global_step'],checkpoint_sha256=job['checkpoint_sha256'],split='all144 Val trajectories',windows=len(dataset),weights='EMA',batch_size=32,seed=0,wall_seconds=time.time()-started,**result))
  print('Val',tag,job['epoch'],result['metrics'],flush=True);del loader,model;torch.cuda.empty_cache()
 save(OUT/'validation_status.json',dict(state='completed'))

def full_rollout(batch_envs,tag_filter=None,device="cuda:0"):
 from types import SimpleNamespace
 from tools.run_policy_rollouts import worker,aggregate
 from grid_splits import load_manifest
 videos=['r04_c04','r04_c12','r12_c04','r12_c12','r08_c08','r04_c05','r04_c13','r12_c05','r12_c13'];ids=videos+[f'r{r:02d}_c{c:02d}' for r in range(17) for c in range(17) if f'r{r:02d}_c{c:02d}' not in videos]
 args=SimpleNamespace(device=device,episode_seconds=32.,scope='grid150_all289_all_checkpoints',execution_horizon=8,record_video=True,video_grid_ids=videos,runtime_profile='fast_cpu16',worker_timeout=2400,start_mode='grasped_center')
 for job in wait_inventory():
  if tag_filter is not None and job['tag']!=tag_filter:continue
  out=OUT/job['tag']/f"epoch_{job['epoch']:03d}"/'rollout'
  if read(out/'summary.json').get('state')=='completed':continue
  save(OUT/(f'rollout_status_{tag_filter}.json' if tag_filter else 'rollout_status.json'),dict(state='running',tag=job['tag'],epoch=job['epoch'],completed=0,total=289,batch_envs=batch_envs))
  started=time.time();rows=[];clips=[]
  for number,start in enumerate(range(0,289,batch_envs)):
   subset=ids[start:start+batch_envs];existing=read(out/f'batch_{number:03d}/status.json')
   if existing.get('state')=='completed' and existing.get('checkpoint_sha256')==job['checkpoint_sha256'] and existing.get('grid_ids')==subset:
    batch_rows=existing['rows'];path=out/f'batch_{number:03d}'
   else:
    path=out/f'batch_{number:03d}'
    # Never overwrite a failed attempt; retries get a distinct directory.
    if path.exists():path=out/f'batch_{number:03d}_retry_{int(time.time())}'
    with (ROOT/f'temp/locks/rollout_cuda_{device.split(":")[-1]}.lock').open('a') as lock:
     fcntl.flock(lock,fcntl.LOCK_EX);batch_rows=worker(Path(job['checkpoint']),path,subset,args,OUT/'STOP_REQUESTED')
   clips.extend(str(p.resolve()) for p in path.glob('videos/*.mp4'));rows.extend(batch_rows);save(out/'progress.json',dict(state='running',completed=len(rows),total=289,epoch=job['epoch'],rows=rows,wall_seconds=time.time()-started));save(OUT/(f'rollout_status_{tag_filter}.json' if tag_filter else 'rollout_status.json'),dict(state='running',tag=job['tag'],epoch=job['epoch'],completed=len(rows),total=289,batch_envs=batch_envs,wall_seconds=time.time()-started));print('Rollout',job['tag'],job['epoch'],len(rows),'/289',flush=True)
  save(out/'summary.json',dict(state='completed',epoch=job['epoch'],global_step=job['global_step'],checkpoint_sha256=job['checkpoint_sha256'],scope=args.scope,evaluation_device=args.device,start_mode=args.start_mode,batch_envs=batch_envs,execution_horizon=8,timeout_s=32,summary=aggregate(rows,ids),rows=rows,videos=clips,wall_seconds=time.time()-started))
 save(OUT/(f'rollout_status_{tag_filter}.json' if tag_filter else 'rollout_status.json'),dict(state='completed'))

def publish():
 sys.path.insert(0,'/workspace/yam_wandb_runtime');import wandb
 from tools.wandb_rollouts import public_metrics,video_key
 jobs=wait_inventory();runs={};cursor=read(OUT/'publish_cursor.json');started=time.time()
 try:
  for tag in TAGS:
   config=read(ROOT/'outputs/direct_grid150_20261118'/tag/'train/config.json');identity=hashlib.sha256(('posthoc289val:'+tag+str(OUT)).encode()).hexdigest()[:12]
   run=wandb.init(project=config['training']['wandb_project'],id=identity,resume='allow',name='seed0_all_checkpoints_full289',group='direct_grid150_full289_offlineval',job_type='checkpoint-evaluation',dir=str(ROOT/'outputs/wandb'),reinit='create_new',config=dict(checkpoints=20,rollout_positions=289,val_scope='all144 Val trajectories,EMA weights',train_loss='original sample-weighted training loss of checkpoint epoch',train_action_loss='mean of recorded Train batch action-loss monitors in checkpoint epoch,not a full Train recomputation',val_loss='full-Val diffusion noise prediction MSE',val_action_loss='full-Val normalized inference-action L1',policy_seed=0,video_positions=9))
   run.define_metric('checkpoint_epoch',hidden=True);run.define_metric('*',step_metric='checkpoint_epoch');runs[tag]=run;save(OUT/tag/'wandb.json',dict(url=run.url,id=identity))
  while True:
   for job in jobs:
    key=f"{job['tag']}/{job['epoch']}";flags=cursor.setdefault(key,{});folder=OUT/job['tag']/f"epoch_{job['epoch']:03d}";run=runs[job['tag']]
    v=read(folder/'validation.json')
    if v.get('state')=='completed' and not flags.get('validation'):
     run.log({'checkpoint_epoch':job['epoch'],'train/loss':job['train_loss'],'train/action_loss':job['train_action_loss'],'val/loss':v['metrics']['loss'],'val/action_loss':v['metrics']['action_loss'],'charts/validation_seconds':v['wall_seconds']});flags['validation']=True;save(OUT/'publish_cursor.json',cursor)
    r=read(folder/'rollout/summary.json')
    if r.get('state')=='completed' and not flags.get('rollout'):
     values=public_metrics(r);values.update({'checkpoint_epoch':job['epoch'],'charts/evaluation_seconds':r['wall_seconds']})
     for clip in r['videos']:values[video_key(clip)]=wandb.Video(clip,format='mp4')
     run.log(values);flags['rollout']=True;save(OUT/'publish_cursor.json',cursor)
   if all(cursor.get(f"{j['tag']}/{j['epoch']}",{}).get('validation') and cursor.get(f"{j['tag']}/{j['epoch']}",{}).get('rollout') for j in jobs):break
   if (OUT/'STOP_REQUESTED').exists():break
   time.sleep(5)
 finally:
  for tag,run in runs.items():
   final=read(OUT/tag/'epoch_150/rollout/summary.json')
   if final.get('state')=='completed':run.summary.update(public_metrics(final));run.summary['checkpoint_epoch']=150
   run.summary['completed_full289_checkpoints']=sum(bool(cursor.get(f"{j['tag']}/{j['epoch']}",{}).get('rollout')) for j in jobs if j['tag']==tag)
   run.finish()
  save(OUT/'publication_status.json',dict(state='completed' if not (OUT/'STOP_REQUESTED').exists() else 'stopped',elapsed_s=time.time()-started))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['inventory','validation','rollout','publish']);p.add_argument('--batch_envs',type=int,default=32);p.add_argument('--tag',choices=TAGS);p.add_argument('--device',default='cuda:0');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 try:
  if a.phase=='inventory':inventory()
  elif a.phase=='validation':full_validation()
  elif a.phase=='rollout':full_rollout(a.batch_envs,a.tag,a.device)
  else:publish()
 except BaseException as e:save(OUT/(f'rollout_error_{a.tag}.json' if a.phase=='rollout' and a.tag else f'{a.phase}_error.json'),dict(error=repr(e)));raise
