"""Matched 16-trajectory DP fine-tuning with uniform vs fixed-target downweighting."""
import sys,json,copy,time,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,h5py,torch
from torch.utils.data import DataLoader,WeightedRandomSampler
from dataset_state_v4 import StateDataset,StateNormalizer
from policies.models import build_policy
from policies.inference import prepare_batch,action_prediction_loss
from train_policy import learning_rate_factor,update_ema,checkpoint_save,atomic_json
from training_precision import configure_precision
from grid_splits import digest
from pause_sampling import pause_weights

BASE=ROOT/'outputs/pause_sampling_c0p50_DP_seed0_20261118'
SOURCE=ROOT/'outputs/c0p50_DP_seed0_20261117/train/checkpoints/epoch_100.pt'
IDS=[f'r{r:02d}_c{c:02d}' for r in [0,6,10,16] for c in [0,6,10,16]]

def dataset(config,normalizer):
    data=StateDataset([ROOT/'outputs/replay_repair_20261116_001/coverage_manifest.json'],split='train',clearance_mm=.5,observation_horizon=2,action_horizon=16,stride=1,action_alignment='official_dp',image_cache_dir=config['training']['image_cache_dir'])
    data.raw.episodes=[e for e in data.episodes if e.grid_id in IDS]
    if len(data.episodes)!=16:raise ValueError('Expected16 verified Train trajectories')
    data.raw.ends=np.cumsum([e.transitions for e in data.episodes]).tolist();data.normalizer=normalizer
    data.audit.update(full_coverage=False,available_positions=16,episodes=16,grid_ids=IDS,transitions=len(data),scope='16 original Train locations, fine-tune from fullgrid checkpoint')
    weights=[]
    for e in data.episodes:
        with h5py.File(e.path) as f:
            meta=json.loads(f.attrs['metadata_json']);a=f['actions/tcp_pose_absolute'][:];t=f['time/action_start_s'][:]
        p=e.path.parent.parent/'expert_diagnostics'/f"batch_{meta['batch_id']:03d}"/f"env_{meta['env_id']:03d}"/'pick_insert_result.json'
        stages=json.loads(p.read_text())['stages'];ends=np.cumsum([s['duration_s'] for s in stages]);labels=np.array([s['stage'] for s in stages])[np.minimum(np.searchsorted(ends,t,side='right'),len(stages)-1)]
        weights.extend(pause_weights(a,t,labels))
    return data,np.asarray(weights)

def run(arm,initial,data,weights):
    out=BASE/arm;out.mkdir(parents=True,exist_ok=False)
    config=copy.deepcopy(initial['config']);config['training'].update(batch_size=8,budget_type="optimizer_updates",num_workers=2,rollout_enabled=False,planned_optimizer_steps=3000,wandb_project='c0p50_DP_pause_sampling_20261118',wandb_group='matched_16traj_seed0',wandb_run_name=arm,wandb_rollout_run_name=arm+'_rollout9',sampling=arm)
    config['training'].pop('epochs',None)
    config['model']['backbone_weights']='none';device='cuda:1';torch.manual_seed(0);np.random.seed(0);torch.cuda.set_device(device);configure_precision('tf32',device);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    model=build_policy(config['model']).to(device);model.load_state_dict(initial['ema'] if initial.get('ema') is not None else initial['model']);model.to(device);model.training_precision='tf32'
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-6)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:learning_rate_factor(s,3000,500))
    probabilities=np.ones(len(data)) if arm=='uniform' else weights
    sampler=WeightedRandomSampler(torch.as_tensor(probabilities,dtype=torch.double),num_samples=3000*8,replacement=True,generator=torch.Generator().manual_seed(0))
    loader=DataLoader(data,batch_size=8,sampler=sampler,num_workers=2,persistent_workers=True,pin_memory=True,generator=torch.Generator().manual_seed(0))
    atomic_json(out/'config.json',config);data.normalizer.save(out/'normalization.json');atomic_json(out/'data_audit.json',dict(train=data.audit,val=dict(available_positions=0,scope='not_evaluated')))
    atomic_json(out/'sampling_audit.json',dict(train_grid_ids=IDS,windows=len(data),weight_min=float(probabilities.min()),weight_mean=float(probabilities.mean()),fraction_downweighted=float(np.mean(probabilities<1)),protected_stages=['close','release'],window_time_compression=False,floor=.25,uniform_replacement_control=True,initialization=str(SOURCE),initialization_uses_prior_fullgrid_training=True))
    started=time.time();status=dict(state='training',run_kind='matched_sampling_finetune_16traj',global_step=0,planned_steps=3000,algorithm='dp',device=device)
    atomic_json(out/'status.json',status)
    def log(kind,step,**values):
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(kind=kind,global_step=step,unix_s=time.time(),**values))+'\n')
    try:
        for step,batch in enumerate(loader,1):
            prepared=prepare_batch(batch,device,config['training']['image_size']);model.train();optimizer.zero_grad(set_to_none=True);values=model.loss(prepared)
            if not torch.isfinite(values['loss']):raise ValueError('Nonfinite loss')
            values['loss'].backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
            optimizer.step();scheduler.step();update_ema(ema,model,.995)
            if step%20==0:
                log('train',step,loss=float(values['loss'].detach()),learning_rate=optimizer.param_groups[0]['lr'],gradient_norm=float(norm));status.update(global_step=step,elapsed_s=time.time()-started);atomic_json(out/'status.json',status)
            if step%500==0:
                with torch.no_grad():metric=float(action_prediction_loss(ema,prepared,seed=123,max_samples=8))
                log('train',step,action_loss=metric)
                checkpoint_save(out/f'checkpoints/step_{step:06d}.pt',dict(schema='yam_policy_checkpoint_v1',config=config,model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),normalization=data.normalizer.stats,global_step=step,next_epoch=0,next_batch=0,collection_metadata=initial['collection_metadata'],run_kind=status['run_kind'],initialization_checkpoint=str(SOURCE),data_signature=digest(data.audit)))
        status.update(state='completed',global_step=3000,elapsed_s=time.time()-started,checkpoint=str(out/'checkpoints/step_003000.pt'));atomic_json(out/'status.json',status)
    except BaseException as e:
        status.update(state='error',error=repr(e));atomic_json(out/'status.json',status);raise
    del loader,model,ema,optimizer,scheduler;torch.cuda.empty_cache()
    subprocess.run([str(ROOT/'tools/python_lab21.sh'),str(ROOT/'tools/wandb_metrics.py'),'--run_dir',str(out)],check=True,cwd=ROOT)

if __name__=='__main__':
    initial=torch.load(SOURCE,map_location='cpu',weights_only=False);normalizer=StateNormalizer(initial['normalization']);data,weights=dataset(initial['config'],normalizer)
    BASE.mkdir(parents=True,exist_ok=True)
    for arm in ['uniform','downweight']:run(arm,initial,data,weights)
