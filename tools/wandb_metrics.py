"""External JSONL -> W&B bridge; no model code or checkpoint modification."""
import argparse,hashlib,json,netrc,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SDK=Path('/workspace/yam_wandb_runtime')
if not (SDK/'wandb').is_dir():raise SystemExit('Install isolated W&B; see docs/WANDB_AND_OUTPUTS.md')
sys.path.insert(0,str(SDK))
import wandb

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def save(path,data):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2)+'\n');t.replace(path)

def has_credentials():
    if os.environ.get('WANDB_API_KEY'):return True
    try:
        host=os.environ.get('WANDB_BASE_URL',wandb.Settings().base_url).split('://')[-1].split('/')[0]
        auth=netrc.netrc(os.environ.get('NETRC')).authenticators(host)
        return bool(auth and auth[2])
    except (OSError,netrc.NetrcParseError):return False

def event_metrics(row):
    """Public curves only; raw JSONL retains diagnostics and recovery counters."""
    kind=row.get('kind','event');result={'global_step':int(row['global_step'])}
    if kind=='epoch_train':
        if 'wall_seconds' in row:result['train/epoch_seconds']=row['wall_seconds']
        return result
    if kind in ('val_subset','val_full','val_full_partial','val'):
        # Fixed monitoring subset is named val; full validation stays separate.
        group='val' if kind=='val_subset' else ('val_full' if kind=='val_full' else kind)
        for key in ('loss','action_loss','l1','kl'):
            if key in row:result[f'{group}/{key}']=row[key]
        if 'wall_seconds' in row:result[f'{group}/seconds']=row['wall_seconds']
        return result
    if kind=='train':
        for key in ('loss','action_loss','l1','kl','learning_rate','gradient_norm','epoch'):
            if key in row:result[f'train/{key}']=row[key]
    return result


def export(directory,args):
    directory=directory.resolve();metrics=directory/'metrics.jsonl'
    if not metrics.exists():raise FileNotFoundError(metrics)
    relative=str(directory.relative_to(ROOT))
    run_id=hashlib.sha256(relative.encode()).hexdigest()[:12]
    bridge_root=ROOT/'outputs/wandb/bridges';bridge_root.mkdir(parents=True,exist_ok=True)
    manifest=bridge_root/f'{run_id}.json';previous=read(manifest)
    mode=('online' if has_credentials() else 'offline') if args.mode=='auto' else args.mode
    if mode=='online' and not has_credentials():raise RuntimeError('Run ./tools/wandb.sh login first; never paste a key in chat')
    content_hash=hashlib.sha256(metrics.read_bytes()).hexdigest()
    if not args.watch and previous.get('state')==('synced' if mode=='online' else 'offline_ready') and previous.get('metrics_sha256')==content_hash and previous.get('mode')==mode:
        print('Already synchronized:',relative,previous.get('url'),flush=True);return
    lock=manifest.with_suffix('.lock');fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.write(fd,str(os.getpid()).encode());os.close(fd)
    run=None
    try:
        config=read(directory/'config.json');status=read(directory/'status.json');audit=read(directory/'data_audit.json')
        train=audit.get('train',{});clearance=train.get('clearance_mm')
        project=args.project or config.get('training',{}).get('wandb_project','yam-pick-insert')
        bridge={'state':'starting','mode':mode,'source_dir':str(directory),'wandb_id':run_id,'project':project,'pid':os.getpid(),'started_unix_s':time.time()}
        save(manifest,bridge)
        run=wandb.init(project=project,entity=args.entity,id=run_id,resume='allow' if mode=='online' else None,
            dir=str(ROOT/'outputs/wandb'),mode=mode,reinit=True,
            name=config.get("training",{}).get("wandb_run_name",f"{directory.name}-c{clearance}-{directory.parent.name}"),group=config.get("training",{}).get("wandb_group",directory.parent.name),
            job_type='training-curves',tags=[directory.name,config.get('model',{}).get('state_representation','unknown-state'),f'clearance-{clearance}'],
            config={'model':config.get('model',{}),'training':config.get('training',{}),'source_run':relative,
                'clearance_mm':clearance,'train_positions':train.get('available_positions'),
                'val_positions':audit.get('val',{}).get('available_positions'),'run_kind':status.get('run_kind'),
                'action_loss_definition':'inference-action normalized L1; train first8 windows of each logged batch, val all selected windows; masks padding and skips DP past action',
                'logging':'external JSONL observer; no images, raw datasets or weights uploaded'})
        run.define_metric('global_step',hidden=True);run.define_metric('*',step_metric='global_step')
        # W&B internal _step counts events; global_step is the x-axis. Validation
        # and epoch summaries share optimizer steps and must not be discarded.
        cursor=previous.get('lines',0) if mode=='online' and previous.get('mode')=='online' and previous.get('state')=='synced' else 0
        lines=0;last_step=0;last_save=0
        bridge.update(state='streaming',url=run.url,entity=run.entity,wandb_dir=run.dir)
        with metrics.open() as stream:
            while True:
                position=stream.tell();line=stream.readline()
                if line and line.endswith('\n'):
                    lines+=1
                    if lines>cursor:
                        row=json.loads(line);last_step=int(row['global_step'])
                        values=event_metrics(row)
                        if row.get('kind')=='epoch_train' and 'samples' in row:
                            run.summary['train_samples_per_epoch']=row['samples']
                        if row.get('kind','').startswith('val') and 'samples' in row:
                            run.summary['validation_samples']=row['samples']
                            run.summary['validation_scope']='fixed_subset' if row['kind']=='val_subset' else row['kind']
                        if len(values)>1:run.log(values)
                else:
                    if line:stream.seek(position)
                    state=read(directory/'status.json')
                    terminal=state.get('state') in ('completed','completed_smoke','stopped','error')
                    if not args.watch or terminal:break
                    if (ROOT/'outputs/wandb/STOP_REQUESTED').exists():break
                    time.sleep(args.interval)
                if time.time()-last_save>3:
                    bridge.update(lines=lines,last_global_step=last_step,updated_unix_s=time.time());save(manifest,bridge);last_save=time.time()
        final=read(directory/'status.json')
        run.summary.update({'training_state':final.get('state'),'epochs_completed':final.get('epochs_completed',0),
            'global_step':final.get('global_step',last_step),'rollout_status':'not inferred from offline loss'})
        if final.get('best_val_loss') is not None:run.summary['best_val_loss']=final['best_val_loss']
        if final.get('best_subset_loss') is not None:run.summary['best_subset_loss']=final['best_subset_loss']
        if final.get('validation_budget'):
            budget=final['validation_budget']
            run.summary.update({'validation_fraction':budget['validation_fraction'],
                'validation_target_fraction':budget['target_fraction'],'last_full_validation_epoch':budget['last_full_epoch'],
                'final_validation_pending':final.get('final_validation_pending',False),
                'validation_over_budget':budget['over_budget']})
        run.finish();run=None
        bridge.update(state='synced' if mode=='online' else 'offline_ready',lines=lines,last_global_step=last_step,metrics_sha256=hashlib.sha256(metrics.read_bytes()).hexdigest(),finished_unix_s=time.time());save(manifest,bridge)
        print(json.dumps({'source':relative,'mode':mode,'events':lines,'url':bridge.get('url')},ensure_ascii=False),flush=True)
    except BaseException as error:
        state=read(manifest);state.update(state='error',error=str(error));save(manifest,state);raise
    finally:
        if run is not None:run.finish(exit_code=1)
        lock.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dirs',nargs='+',type=Path)
    p.add_argument('--project',default=None);p.add_argument('--entity')
    p.add_argument('--mode',choices=['auto','online','offline'],default='auto')
    p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=float,default=3)
    args=p.parse_args()
    if args.watch and (not args.run_dirs or len(args.run_dirs)!=1):p.error('--watch requires exactly one run directory')
    directories=args.run_dirs or sorted([p.parent for base in [ROOT/'outputs/policy_pose_v3_c0p50_seed0_20261113_001',ROOT/'outputs/multiclearance_pose_v3_20261113_001'] for p in base.rglob('metrics.jsonl')])
    for directory in directories:export(directory,args)
if __name__=='__main__':main()
