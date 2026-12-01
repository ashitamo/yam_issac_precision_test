"""Bounded official-policy memorization diagnostic; one verified Train episode, no Val."""
import argparse,copy,hashlib,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import h5py,numpy as np,torch
from dataset_v2 import AbsoluteTcpDataset,inspect_episode
from dataset_pose_v3 import PoseDataset,PoseNormalizer
from training_image_cache import load_cache
from grid_splits import load_manifest,digest
from policies.models import build_policy
from policies.inference import action_prediction_loss
from train_policy import learning_rate_factor,update_ema,atomic_json,checkpoint_save,collection_metadata
from training_precision import configure_precision

def make_dataset(config,grid_id='r08_c08'):
    selection=json.loads((ROOT/'outputs/replay_repair_20261116_001/coverage_manifest.json').read_text())
    selected=selection['datasets']['0.50'][grid_id];path=Path(selected['file']).resolve()
    proof=json.loads(Path(selected['validation']).read_text());matches=[r for r in proof['rows'] if Path(r['source_file']).resolve()==path and r['grid_id']==grid_id]
    if proof.get('state')!='completed' or len(matches)!=1 or not matches[0]['task_success'] or not matches[0]['source_unchanged']:raise ValueError('Require verified source recording')
    metadata=collection_metadata(path);worker=path.parent.parent
    entries=json.loads((worker/'manifest.json').read_text())['episodes'];entry=next(e for e in entries if (worker/e['file']).resolve()==path)
    if not entry['episode_success'] or not entry['structure_valid']:raise ValueError('Require successful structural validation')
    split=load_manifest();point=next(p for p in split['points'] if p['grid_id']==grid_id)
    if grid_id not in split['groups']['train']:raise ValueError('Only Train trajectory may be memorized')
    episode,source,contract=inspect_episode(path,entry,point,.5)
    if metadata['source_sha256']!=source:raise ValueError('Episode/batch source mismatch')
    raw=AbsoluteTcpDataset.__new__(AbsoluteTcpDataset);raw.episodes=[episode];raw.observation_horizon=2;raw.action_horizon=16;raw.stride=1;raw.normalizer=None;raw.ends=[episode.transitions]
    raw.audit=dict(split='train',clearance_mm=.5,split_manifest_sha256=digest(split),collection_source_sha256=source,collection_contract_sha256=contract,expected_positions=145,available_positions=1,missing_grid_ids=[g for g in split['groups']['train'] if g!=grid_id],full_coverage=False,episodes=1,transitions=episode.transitions,grid_ids=[grid_id])
    raw.image_cache_paths,cache_hash=load_cache(config['training']['image_cache_dir'],[episode])
    data=PoseDataset.__new__(PoseDataset);data.raw=raw;data.action_alignment=config['model']['action_alignment'];data.image_cache_manifest_sha256=cache_hash;data.normalizer=PoseNormalizer.fit(data,'physical')
    return data,metadata

def main():
    p=argparse.ArgumentParser();p.add_argument('--algorithm',choices=['act','dp'],required=True);p.add_argument('--device',required=True);p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--steps',type=int,default=3000);p.add_argument('--initialize_from',type=Path);a=p.parse_args()
    if a.steps<=500:raise ValueError('Diagnostic budget must exceed500-step warmup')
    out=a.output_dir;out.mkdir(parents=True,exist_ok=False);cfg=json.loads((ROOT/f'configs/{a.algorithm}_pose_v6_scratch100_c0p50.json').read_text())
    cfg['model']['image_size']=cfg['training']['image_size'];cfg['training'].update(epochs=math.ceil(a.steps/10),num_workers=0,rollout_enabled=False,diagnostic_scope='single_verified_train_trajectory_no_validation',planned_optimizer_steps=a.steps,wandb_run_name=a.algorithm.upper()+'_center_memorization')
    for k in ('rollout_grid_ids','rollout_video_grid_ids'):cfg['training'].pop(k,None)
    torch.set_num_threads(1);torch.cuda.set_device(a.device);torch.manual_seed(0);configure_precision('tf32',a.device);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    data,metadata=make_dataset(cfg);atomic_json(out/'config.json',cfg);data.normalizer.save(out/'normalization.json');atomic_json(out/'data_audit.json',dict(train=data.audit,val={'available_positions':0,'scope':'not_evaluated'}))
    # Same Dataset tensors, preloaded only to eliminate I/O from this small diagnostic.
    items=[data[i] for i in range(len(data))]
    resident=dict(observations={k:torch.stack([r['observations'][k] for r in items]).to(a.device) for k in ('rgb','state')},**{k:torch.stack([r[k] for r in items]).to(a.device) for k in ('actions','action_valid','is_pad')});del items
    initialization=None
    if a.initialize_from is not None:
        initialization=torch.load(a.initialize_from,map_location='cpu',weights_only=False)
        if initialization['config']['model']['algorithm']!=a.algorithm or initialization['normalization'].get('physical_bounds')!=data.normalizer.stats.get('physical_bounds'):raise ValueError('Initialization interface/normalization differs')
    model=build_policy(dict(cfg['model'],backbone_weights='none') if initialization is not None else cfg['model']).to(a.device)
    if initialization is not None:
        model.load_state_dict(initialization['ema'] if initialization.get('ema') is not None else initialization['model']);model.to(a.device)
    model.training_precision='tf32'
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['training']['learning_rate'],weight_decay=cfg['training']['weight_decay'])
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:learning_rate_factor(s,a.steps,500));ema=copy.deepcopy(model).eval().requires_grad_(False) if a.algorithm=='dp' else None
    step=0;epoch=0;started=time.time();permutation=torch.Generator(device=a.device).manual_seed(0)
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'dataset_pose_v3.py',ROOT/'policies/models.py',ROOT/'policies/inference.py',ROOT/'pose_repr.py']}
    status=dict(state='training',run_kind='single_trajectory_diagnostic_no_validation',algorithm=a.algorithm,device=a.device,planned_steps=a.steps,planned_epochs=math.ceil(a.steps/10),train_positions=1,val_positions=0,grid_id='r08_c08',transitions=len(data),started_unix_s=started)
    if initialization is not None:
        status['run_kind']='single_trajectory_finetune_from_fullgrid100_no_validation'
        status['initialization_checkpoint']=str(a.initialize_from.resolve())
    def event(kind,**values):
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(kind=kind,global_step=step,unix_s=time.time(),**values))+'\n')
    def save():
        checkpoint_save(out/f'checkpoints/step_{step:06d}.pt',dict(schema='yam_policy_checkpoint_v1',config=cfg,model=model.state_dict(),ema=ema.state_dict() if ema else None,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),normalization=data.normalizer.stats,global_step=step,next_epoch=epoch,next_batch=0,collection_metadata=metadata,run_kind=status['run_kind'],training_source_sha256=sources,data_signature=digest(data.audit),initialization_checkpoint=str(a.initialize_from.resolve()) if a.initialize_from is not None else None))
    try:
        while step<a.steps:
            epoch+=1;model.train();indices=torch.randperm(len(data),device=a.device,generator=permutation);epoch_start=time.perf_counter()
            for ix in indices.split(64):
                batch=dict(observations={k:v[ix] for k,v in resident['observations'].items()},**{k:resident[k][ix] for k in ('actions','action_valid','is_pad')})
                optimizer.zero_grad(set_to_none=True);values=model.loss(batch)
                if not torch.isfinite(values['loss']):raise ValueError('Nonfinite loss')
                values['loss'].backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
                optimizer.step();scheduler.step();step+=1
                if ema is not None:update_ema(ema,model,.995)
                if step%20==0 or step==1:
                    event('train',epoch=epoch,loss=float(values['loss'].detach()),learning_rate=optimizer.param_groups[0]['lr'],gradient_norm=float(norm))
                    status.update(global_step=step,epochs_completed=epoch-1,elapsed_s=time.time()-started);atomic_json(out/'status.json',status)
                if step%500==0:
                    metric=action_prediction_loss(ema if ema is not None else model,batch,seed=123,max_samples=8)
                    event('train_action_probe',epoch=epoch,action_loss=float(metric));save()
                if step>=a.steps:break
            event('epoch_train',epoch=epoch,samples=len(data),wall_seconds=time.perf_counter()-epoch_start)
        status.update(state='completed',global_step=step,epochs_completed=epoch,finished_unix_s=time.time(),elapsed_s=time.time()-started,checkpoint=str((out/f'checkpoints/step_{step:06d}.pt').resolve()));atomic_json(out/'status.json',status)
    except BaseException as error:
        status.update(state='error',global_step=step,error=str(error));atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
