"""ACT/DP training, held-out validation, versioned checkpoints and exact cursor resume."""
import argparse
from bisect import bisect_right
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

from dataset_v2 import AbsoluteTcpDataset,Normalizer
from grid_splits import DEFAULT_MANIFEST,digest,load_manifest
from validation_schedule import ValidationBudget,fixed_subset_indices
from training_precision import configure_precision,autocast_training
from policies import build_policy
from policies.inference import prepare_batch,action_prediction_loss

ROOT=Path(__file__).resolve().parent


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def checkpoint_save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temp);temp.replace(path)


def source_hashes():
    files=[ROOT/'train_policy.py',ROOT/'validation_schedule.py',ROOT/'training_precision.py',ROOT/'dataset_v2.py',ROOT/'grid_splits.py',*sorted((ROOT/'policies').glob('*.py'))]
    files += sorted((ROOT/'third_party/act').rglob('*.py')) + sorted((ROOT/'third_party/diffusion_policy/diffusion_policy').rglob('*.py'))
    files += [ROOT/'third_party/policies.lock.json']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def data_signature(train,val):
    def describe(dataset):
        return dict(source=dataset.audit['collection_source_sha256'],runtime=dataset.audit['collection_contract_sha256'],
            split=dataset.audit['split_manifest_sha256'],clearance_mm=dataset.audit['clearance_mm'],
            image_cache_manifest_sha256=getattr(dataset,'image_cache_manifest_sha256',None),
            files=[dict(path=str(e.path),grid_id=e.grid_id,transitions=e.transitions,
                        bytes=e.path.stat().st_size,mtime_ns=e.path.stat().st_mtime_ns) for e in dataset.episodes])
    return digest(dict(train=describe(train),val=describe(val)))


def collection_metadata(path):
    directory=path.parent
    while not (directory/'environment_config.json').is_file():
        if directory==directory.parent:raise FileNotFoundError('No worker environment_config.json for '+str(path))
        directory=directory.parent
    return json.loads((directory/'environment_config.json').read_text())


def learning_rate_factor(step,total_steps,warmup_steps=0):
    if total_steps<1 or not 0<=warmup_steps<total_steps:raise ValueError('Invalid LR schedule steps')
    if step<warmup_steps:return (step+1)/warmup_steps
    progress=min(1.,max(0.,(step-warmup_steps)/(total_steps-warmup_steps)))
    return .5*(1+math.cos(math.pi*progress))


def training_epochs(total,divisions):
    return {math.ceil(total*k/divisions) for k in range(1,divisions+1)}


def rng_state(device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)


def restore_rng(state,device):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if device.type=='cuda' and state['cuda'] is not None:torch.cuda.set_rng_state(state['cuda'],device)


@torch.no_grad()
def update_ema(ema,model,decay):
    for target,current in zip(ema.parameters(),model.parameters()):target.lerp_(current,1-decay)
    for target,current in zip(ema.buffers(),model.buffers()):target.copy_(current)


def validate(model,loader,device,image_size,seed,max_batches=None,max_seconds=None):
    model.eval();generator=torch.Generator(device=device).manual_seed(seed+100000)
    totals={};samples=0;batches=0;start=time.perf_counter();last_batch_seconds=0.
    iterator=iter(loader)
    with torch.no_grad():
        while batches<len(loader):
            if max_batches is not None and batches>=max_batches:break
            remaining=None if max_seconds is None else max_seconds-(time.perf_counter()-start)
            if remaining is not None and remaining<=max(.001,last_batch_seconds*1.5):break
            batch_start=time.perf_counter()
            batch=next(iterator)
            prepared=prepare_batch(batch,device,image_size)
            with autocast_training(getattr(model,'training_precision','fp32'),device):
                values=model.loss(prepared,generator=generator)
            if getattr(model,'action_loss_monitor',False):
                values['action_loss']=action_prediction_loss(model,prepared,seed+100000+batches)
            size=len(batch['actions']);samples+=size;batches+=1
            for key,value in values.items():
                if not torch.isfinite(value):raise RuntimeError('Non-finite validation metric: '+key)
                totals[key]=totals.get(key,0.)+float(value)*size
            last_batch_seconds=time.perf_counter()-batch_start
    del iterator  # Include DataLoader worker teardown in the caller's budget timer.
    if not samples and max_seconds is None:raise RuntimeError('Validation loader has no samples')
    return dict(metrics={key:value/samples for key,value in totals.items()} if samples else {},
                samples=samples,batches=batches,complete=batches==len(loader))


def train(args):
    config=json.loads(args.config.read_text())
    config=copy.deepcopy(config)
    model_config,options=config['model'],config['training']
    if args.smoke:
        model_config.update(hidden_dim=64,action_horizon=8)
        if model_config['algorithm']=='act':model_config.update(heads=4,layers=1,dropout=0.)
        else:model_config.update(channels=[32,64,128],diffusion_steps=20,inference_steps=4)
        options.update(epochs=2,batch_size=2,num_workers=0,image_size=[64,96],log_every=1,warmup_steps=0)
    model_config['image_size']=options['image_size']
    if args.epochs is not None:options['epochs']=args.epochs
    if args.batch_size is not None:options['batch_size']=args.batch_size
    if args.num_workers is not None:options['num_workers']=args.num_workers
    if args.seed is not None:options['seed']=args.seed
    if args.backbone is not None:model_config['backbone']=args.backbone
    if args.smoke:model_config['backbone_weights']='none'
    if min(options['epochs'],options['batch_size'])<1 or options['num_workers']<0:
        raise ValueError('Invalid training counts')
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_device(device)
    seed=options['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    precision=options.get('precision','fp32')
    configure_precision(precision,device)
    if precision=='bf16':model_config['fp32_action_head']=True
    output=args.output_dir.resolve()
    frozen_sources=source_hashes()
    latest=output/'checkpoints/latest.pt'
    initialization=None
    if args.resume and getattr(args,'initialize_from',None):raise ValueError('Choose resume or initialization, not both')
    if args.resume:
        state=torch.load(latest,map_location='cpu',weights_only=False)
        if state.get('schema')!='yam_policy_checkpoint_v1':raise ValueError('Unsupported checkpoint')
        if state['config']!=config:raise ValueError('Resume model/training configuration differs')
        if state['training_source_sha256']!=frozen_sources:raise ValueError('Training source changed; refusing mixed-version resume')
        normalizer=Normalizer(state['normalization'],options['normalization'])
    else:
        if output.exists() and any(output.iterdir()):raise FileExistsError('Choose a new output directory or --resume')
        state=None;normalizer=None
        if getattr(args,'initialize_from',None):
            initialization=torch.load(args.initialize_from,map_location='cpu',weights_only=False)
            if initialization.get('schema')!='yam_policy_checkpoint_v1':raise ValueError('Unsupported initialization checkpoint')
            if initialization['config']['model']['algorithm']!=model_config['algorithm']:raise ValueError('Initialization algorithm mismatch')
            if initialization['config']['training']['normalization']!=options['normalization']:raise ValueError('Initialization normalization mode mismatch')
            for key in ('observation_horizon','action_horizon','state_representation','action_representation','state_dim','action_dim','image_size'):
                if initialization['config']['model'].get(key)!=model_config.get(key):raise ValueError('Initialization interface mismatch: '+key)
            normalizer=Normalizer(initialization['normalization'],options['normalization'])
    if (output/'STOP_REQUESTED').exists():raise RuntimeError('Remove the explicit STOP_REQUESTED marker before resuming')
    common=dict(clearance_mm=args.clearance_mm,split_manifest=args.split_manifest,
        observation_horizon=model_config['observation_horizon'],action_horizon=model_config['action_horizon'],
        stride=options['stride'],require_full_coverage=not args.allow_partial)
    if 'action_alignment' in model_config:common['action_alignment']=model_config['action_alignment']
    if options.get('image_cache_dir'):common['image_cache_dir']=options['image_cache_dir']
    train_data=AbsoluteTcpDataset(args.data_dirs,split='train',normalizer=normalizer,**common)
    val_data=AbsoluteTcpDataset(args.data_dirs,split='val',normalizer=normalizer,**common)
    signature=data_signature(train_data,val_data)
    if initialization is not None:
        normalizer.check(train_data.audit);normalizer.check(val_data.audit)
    if state is not None and state['data_signature']!=signature:
        raise ValueError('Train/Val episode set changed; start a new run rather than resuming on growing data')
    if normalizer is None:
        normalizer=Normalizer.fit(train_data,options['normalization'])
        normalizer.check(val_data.audit)
        train_data.normalizer=val_data.normalizer=normalizer
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'config.json',config)
    atomic_json(output/'data_audit.json',dict(train=train_data.audit,val=val_data.audit,data_signature=signature))
    if not (output/'normalization.json').exists():normalizer.save(output/'normalization.json')
    effective_config=dict(model_config,backbone_weights='none') if args.resume or initialization is not None else model_config
    model=build_policy(effective_config).to(device)
    model.action_loss_monitor=options.get('action_loss_monitor',True)
    model.training_precision=precision
    if initialization is not None:
        model.load_state_dict(initialization['ema'] if initialization.get('ema') is not None else initialization['model'])
        model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=options['learning_rate'],weight_decay=options['weight_decay'])
    steps_per_epoch=math.ceil(len(train_data)/options['batch_size'])
    total_steps=options['epochs']*steps_per_epoch
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:learning_rate_factor(step,total_steps,options.get('warmup_steps',0)))
    ema=copy.deepcopy(model).eval().requires_grad_(False) if options['ema_decay']>0 else None
    global_step=0;epoch_start=0;batch_start=0;best=float('inf')
    if state is not None:
        model.load_state_dict(state['model']);model.to(device);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        if ema is not None:ema.load_state_dict(state['ema']);ema.to(device)
        global_step=state['global_step'];epoch_start=state['next_epoch'];batch_start=state['next_batch'];best=state['best_val']
        restore_rng(state['rng'],device)
        if args.max_steps is not None and args.max_steps<=global_step:
            raise ValueError('Resume max_steps must exceed the saved global step')
    metadata=collection_metadata(train_data.episodes[0].path)
    run_kind='smoke' if args.smoke or args.max_steps is not None else ('partial_pilot' if args.allow_partial else 'formal')
    report=dict(state='training',algorithm=model_config['algorithm'],run_kind=run_kind,device=str(device),
        global_step=global_step,epochs_completed=epoch_start,planned_epochs=options['epochs'],data_signature=signature,
        train_positions=train_data.audit['available_positions'],val_positions=val_data.audit['available_positions'],
        full_coverage=train_data.audit['full_coverage'] and val_data.audit['full_coverage'],
        resume_count=(state.get('resume_count',0)+1 if state else 0))
    if initialization is not None:report['initialization_checkpoint']=str(args.initialize_from.resolve())
    elif state is not None and state.get('initialization_checkpoint'):report['initialization_checkpoint']=state['initialization_checkpoint']
    budget=ValidationBudget(options['validation_budget'],state.get('validation_budget') if state else None) if options.get('validation_budget') else None
    writer=None
    before_logger=rng_state(device)
    if not args.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer=SummaryWriter(str(output/'tensorboard'))
        except ImportError:report['tensorboard']='unavailable; JSONL metrics remain enabled'
    restore_rng(before_logger,device)
    def event(kind,values):
        value=dict(kind=kind,global_step=global_step,unix_s=time.time(),**values)
        with (output/'metrics.jsonl').open('a') as stream:stream.write(json.dumps(value)+'\n')
        if writer:
            for key,number in values.items():
                if isinstance(number,(float,int)):writer.add_scalar(kind+'/'+key,number,global_step)
    def save(next_epoch,next_batch,path=latest):
        if source_hashes()!=frozen_sources:raise RuntimeError('Training source changed during this run')
        checkpoint=dict(schema='yam_policy_checkpoint_v1',config=config,model=model.state_dict(),
            ema=ema.state_dict() if ema is not None else None,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            normalization=normalizer.stats,global_step=global_step,next_epoch=next_epoch,next_batch=next_batch,
            best_val=best,rng=rng_state(device),data_signature=signature,training_source_sha256=frozen_sources,
            collection_metadata=metadata,run_kind=run_kind,resume_count=report['resume_count'],initialization_checkpoint=report.get('initialization_checkpoint'))
        if budget is not None:checkpoint['validation_budget']=budget.state_dict()
        checkpoint['epoch_accumulator']=dict(sums=totals,samples=samples) if next_batch else dict(sums={},samples=0)
        checkpoint_save(path,checkpoint)
    save_epochs=training_epochs(options['epochs'],20)
    evaluation_every=options.get('evaluation_every_epochs',10)
    rollout_epochs=set(range(evaluation_every,options['epochs']+1,evaluation_every))
    if options.get('fixed_validation_samples'):rollout_epochs.add(options['epochs'])
    val_generator=torch.Generator().manual_seed(seed+99999)
    val_loader=DataLoader(val_data,batch_size=options['batch_size'],shuffle=False,num_workers=options['num_workers'],
                          generator=val_generator,pin_memory=device.type=='cuda')
    max_val=2 if args.smoke else args.val_batches
    subset_loader=None
    if budget is not None or options.get('fixed_validation_samples'):
        indices=fixed_subset_indices(val_data.ends,budget.subset_samples if budget is not None else options['fixed_validation_samples'],seed+99999)
        plan=dict(schema='yam_fixed_validation_subset_v1',indices=indices,seed=seed+99999,
            data_signature=signature,split_manifest_sha256=val_data.audit['split_manifest_sha256'],
            grid_ids=[val_data.episodes[bisect_right(val_data.ends,i)].grid_id for i in indices])
        subset_file=output/'validation_subset.json'
        if subset_file.exists() and json.loads(subset_file.read_text())!=plan:
            raise ValueError('Validation subset changed; refusing mixed monitoring series')
        atomic_json(subset_file,plan)
        subset_loader=DataLoader(Subset(val_data,indices),batch_size=options['batch_size'],shuffle=False,
            num_workers=options['num_workers'],generator=torch.Generator().manual_seed(seed+99998),pin_memory=device.type=='cuda')
    stopped=False;stop_reason=None;cursor=(epoch_start,batch_start)
    atomic_json(output/'status.json',report)
    try:
        for epoch in range(epoch_start,options['epochs']):
            if budget is not None and device.type=='cuda':torch.cuda.synchronize(device)
            training_start=time.perf_counter()
            model.train();generator=torch.Generator().manual_seed(seed+epoch)
            loader=DataLoader(train_data,batch_size=options['batch_size'],shuffle=True,num_workers=options['num_workers'],
                              generator=generator,pin_memory=device.type=='cuda')
            previous=state.get('epoch_accumulator',{}) if state is not None and epoch==epoch_start and batch_start else {}
            totals=dict(previous.get('sums',{}));samples=previous.get('samples',0)
            for batch_index,batch in enumerate(loader):
                if epoch==epoch_start and batch_index<batch_start:continue
                if (args.max_steps is not None and global_step>=args.max_steps) or (output/'STOP_REQUESTED').exists():
                    stopped=True;stop_reason='max_steps' if args.max_steps is not None and global_step>=args.max_steps else 'stop_requested'
                    cursor=(epoch,batch_index);break
                prepared=prepare_batch(batch,device,options['image_size'])
                optimizer.zero_grad(set_to_none=True)
                with autocast_training(precision,device):
                    values=model.loss(prepared)
                if not torch.isfinite(values['loss']):raise RuntimeError('Non-finite training loss')
                values['loss'].backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),options['gradient_clip'])
                if not torch.isfinite(norm):raise RuntimeError('Non-finite gradient norm')
                optimizer.step();scheduler.step();global_step+=1
                if ema is not None:update_ema(ema,model,options['ema_decay'])
                size=len(batch['actions']);samples+=size
                for key,value in values.items():totals[key]=totals.get(key,0.)+float(value.detach())*size
                cursor=(epoch+1,0) if batch_index+1==len(loader) else (epoch,batch_index+1)
                if global_step%options['log_every']==0 or global_step==1:
                    logged_values={k:float(v.detach()) for k,v in values.items()}
                    if model.action_loss_monitor:
                        logged_values['action_loss']=float(action_prediction_loss(model,prepared,seed+global_step,max_samples=8))
                    event('train',dict(epoch=epoch+1,**logged_values,
                        learning_rate=optimizer.param_groups[0]['lr'],gradient_norm=float(norm)))
                    report.update(global_step=global_step,epoch_in_progress=epoch+1)
                    atomic_json(output/'status.json',report)
            if device.type=='cuda':torch.cuda.synchronize(device)
            epoch_training_seconds=time.perf_counter()-training_start
            if budget is None and options.get('fixed_validation_samples'):
                validation=dict(metrics={},samples=0,batches=0,complete=False,kind='skip')
                if not stopped and epoch+1 in rollout_epochs:
                    val_start=time.perf_counter()
                    validation=validate(ema if ema is not None else model,subset_loader,device,options['image_size'],seed)
                    event('val_subset',dict(epoch=epoch+1,**validation['metrics'],samples=validation['samples'],complete=False,subset_complete=validation['complete'],wall_seconds=time.perf_counter()-val_start))
                    if validation['metrics']['loss']<best:
                        best=validation['metrics']['loss'];save(*cursor,path=output/'checkpoints/best_subset.pt')
            elif budget is None and options.get('full_validation_every_epochs') and epoch+1 not in rollout_epochs:
                validation=dict(metrics={},samples=0,batches=0,complete=False,kind='skip')
            elif budget is None:
                validation=validate(ema if ema is not None else model,val_loader,device,options['image_size'],seed,max_val)
                event('val',dict(epoch=epoch+1,**validation['metrics'],samples=validation['samples'],complete=validation['complete'],epoch_complete=not stopped))
                if (not stopped or run_kind=='smoke') and validation['metrics']['loss']<best:
                    best=validation['metrics']['loss'];save(*cursor,path=output/'checkpoints/best_val.pt')
            else:
                if device.type=='cuda':torch.cuda.synchronize(device)
                budget.training_seconds+=time.perf_counter()-training_start
                kind,reason=budget.plan(epoch+1,options['epochs'],len(val_data)) if not stopped else ('skip','training_interrupted')
                if kind=='subset' and len(subset_loader.dataset)==len(val_data):
                    kind,reason='full','subset_covers_full_dataset'
                validation=dict(metrics={},samples=0,batches=0,complete=False,kind=kind,reason=reason)
                if kind!='skip':
                    available=budget.credit;validation_start=time.perf_counter()
                    validation=validate(ema if ema is not None else model,val_loader if kind=='full' else subset_loader,
                        device,options['image_size'],seed,max_val,max_seconds=available)
                    if device.type=='cuda':torch.cuda.synchronize(device)
                    seconds=time.perf_counter()-validation_start
                    loader_complete=validation['complete'];complete=kind=='full' and loader_complete
                    validation.update(kind=kind,reason=reason,loader_complete=loader_complete,complete=complete,wall_seconds=seconds)
                    budget.record(seconds,validation['samples'],full_complete=complete,epoch=epoch+1)
                    event_kind='val_full' if complete else ('val_full_partial' if kind=='full' else 'val_subset')
                    event(event_kind,dict(epoch=epoch+1,**validation['metrics'],samples=validation['samples'],
                        complete=complete,loader_complete=loader_complete,wall_seconds=seconds))
                    loss=validation['metrics'].get('loss')
                    if loss is not None and complete and loss<best:
                        best=loss;save(*cursor,path=output/'checkpoints/best_val.pt')
                    if loss is not None and kind=='subset' and loader_complete and loss<budget.best_subset_loss:
                        budget.best_subset_loss=loss;save(*cursor,path=output/'checkpoints/best_subset.pt')
                else:event('val_skipped',dict(epoch=epoch+1,reason=reason))
                report.update(validation_budget=budget.summary(),best_subset_loss=budget.best_subset_loss if math.isfinite(budget.best_subset_loss) else None)
                event('validation_budget',dict(epoch=epoch+1,**budget.summary()))
            if samples:event('epoch_train',dict(epoch=epoch+1,wall_seconds=epoch_training_seconds,**{k:v/samples for k,v in totals.items()},samples=samples,epoch_complete=not stopped))
            save(*cursor)
            if not stopped:
                report['epochs_completed']=epoch+1
                if epoch+1 in save_epochs or epoch+1 in rollout_epochs:
                    path=output/f'checkpoints/epoch_{epoch+1:03d}.pt';save(*cursor,path=path)
                if epoch+1 in rollout_epochs:
                    requests=output/'rollout_requests';requests.mkdir(exist_ok=True)
                    split=load_manifest(args.split_manifest)
                    selected=options.get('rollout_grid_ids')
                    if selected is not None and (not 1<=len(selected)<=17 or len(set(selected))!=len(selected) or not set(selected)<=set(split['groups']['train']+split['groups']['val'])):
                        raise ValueError('Diagnostic rollout requires1–17 unique known grid positions')
                    request=dict(schema='yam_rollout_request_v2' if selected is not None else 'yam_rollout_request_v1',
                        state='pending_runner',checkpoint=str((output/f'checkpoints/epoch_{epoch+1:03d}.pt').resolve()),
                        split_manifest_sha256=digest(split),grid_ids=selected if selected is not None else split['groups']['rollout_train']+split['groups']['rollout_val'],
                        train_positions=len(set(selected)&set(split['groups']['train'])) if selected is not None else 16,
                        val_positions=len(set(selected)&set(split['groups']['val'])) if selected is not None else 16,reset_strategy='fresh_process')
                    if selected is not None:request.update(scope='development_subset',runtime_profile=options.get('rollout_runtime_profile'),execution_horizon=options.get('rollout_execution_horizon',8),record_video=options.get('rollout_record_video',False),video_grid_ids=options.get('rollout_video_grid_ids'),start_mode=options.get('rollout_start_mode'))
                    atomic_json(requests/f'epoch_{epoch+1:03d}.json',request)
                    if options.get('rollout_enabled',False):
                        import subprocess
                        lock=output/'rollout_runner.lock'
                        if not lock.exists():
                            command=[str(ROOT/'tools/python_lab21.sh'),'-u',str(ROOT/'tools/run_policy_rollouts.py'),'--run_dirs',str(output),'--watch','--device',options.get('rollout_device','cuda:0'),'--batch_envs',str(options.get('rollout_batch_envs',4)),'--min_free_mib','6000']
                            if options.get('rollout_wandb',False):command.append('--wandb')
                            with (output/'rollout_runner.log').open('a') as log:
                                subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            report.update(global_step=global_step,best_val_loss=best if math.isfinite(best) else None,last_validation=validation,
                          next_epoch=cursor[0],next_batch=cursor[1])
            atomic_json(output/'status.json',report)
            if stopped:break
        if budget is not None:
            report['final_full_validation_completed']=budget.last_full_epoch==options['epochs']
            report['final_validation_pending']=not stopped and budget.last_full_epoch!=options['epochs']
        if options.get('fixed_validation_samples'):
            report['final_full_validation_completed']=False;report['final_validation_pending']=True
        report.update(state='completed_smoke' if stopped and stop_reason=='max_steps' else ('stopped' if stopped else 'completed'),
                      global_step=global_step,stop_reason=stop_reason,checkpoint=str(latest))
        atomic_json(output/'status.json',report)
        print(json.dumps(report,indent=2),flush=True)
    except BaseException as error:
        report.update(state='error',error=str(error),global_step=global_step)
        atomic_json(output/'status.json',report)
        raise
    finally:
        if writer:writer.close()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--data_dirs',nargs='+',type=Path,required=True)
    parser.add_argument('--output_dir',type=Path,required=True)
    parser.add_argument('--clearance_mm',type=float,required=True)
    parser.add_argument('--split_manifest',type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--allow_partial',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--initialize_from',type=Path,help='New run from weights and their original Train-only normalizer; fresh optimizer')
    parser.add_argument('--max_steps',type=int)
    parser.add_argument('--val_batches',type=int)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--batch_size',type=int)
    parser.add_argument('--num_workers',type=int)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--backbone',choices=['resnet18','tiny'])
    parser.add_argument('--no_tensorboard',action='store_true')
    args=parser.parse_args()
    if args.max_steps is not None and args.max_steps<1:parser.error('max_steps must be positive')
    if args.val_batches is not None and args.val_batches<1:parser.error('val_batches must be positive')
    train(args)


if __name__=='__main__':
    main()
