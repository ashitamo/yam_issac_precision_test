"""Durable one-clearance collection: fresh worker per batch, pilot gate first."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from grid_splits import DEFAULT_MANIFEST,digest,load_manifest

ROOT=Path(__file__).resolve().parent
PRODUCERS=['env_config.py','robot_yam.py','env_yam.py','env_expert.py','env_task.py',
           'env_dataset.py','env_workspace_grid.py','env_profiling.py','record_expert_data.py']
LOCKED_FILES=PRODUCERS+['collect_dataset.py','dataset_v2.py','grid_splits.py']


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)


def source_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in LOCKED_FILES}


def asset_hashes():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'assets').rglob('*')) if p.is_file()}


def collection_order(manifest):
    pilot=[grid for pair in zip(manifest['groups']['rollout_train'],manifest['groups']['rollout_val']) for grid in pair]
    return pilot+[grid for grid in manifest['groups']['final_all'] if grid not in pilot]


def pilot_gate(cases,order):
    selected=[cases[grid] for grid in order[:32]]
    if not all(row['status'] in ('success','task_failure') for row in selected):
        return 'pending'
    return 'passed' if all(row['status']=='success' for row in selected) else 'failed'


def pilot_blocks_expansion(cases,order,continue_after_failure=False):
    gate=pilot_gate(cases,order)
    return gate!='passed' and not (continue_after_failure and gate=='failed')


def allow_supervisor_revision(directory,state,frozen):
    """Record a supervisor-only revision; never migrate producer/loader/asset changes."""
    changed={key for key in set(state['sources'])|set(frozen) if state['sources'].get(key)!=frozen.get(key)}
    if changed!={'collect_dataset.py'}:
        raise RuntimeError('Only a supervisor-only revision is allowed for explicit failed-pilot continuation')
    old=directory/'source_snapshot/collect_dataset.py'
    original=state.get('supervisor_revisions',[{}])[0].get('previous_sha256',state['sources']['collect_dataset.py'])
    if hashlib.sha256(old.read_bytes()).hexdigest()!=original:
        raise RuntimeError('Original supervisor snapshot verification failed')
    revisions=state.setdefault('supervisor_revisions',[])
    target=directory/'supervisor_revisions'/f'{len(revisions)+1:03d}'
    target.mkdir(parents=True,exist_ok=False)
    shutil.copy2(ROOT/'collect_dataset.py',target/'collect_dataset.py')
    record=dict(previous_sha256=state['sources']['collect_dataset.py'],current_sha256=frozen['collect_dataset.py'],
        reason='User explicitly authorized continuing the 17x17 grid after pilot failure; preserve all outcomes',
        created_unix_s=time.time(),snapshot=str(target.relative_to(directory)))
    atomic_json(target/'revision.json',record)
    revisions.append(record);state['sources']=frozen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir',type=Path,required=True)
    parser.add_argument('--clearance_mm',type=float,choices=[1.,.5,.25,.1],default=.5)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--num_envs',type=int,default=4)
    parser.add_argument('--split_manifest',type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument('--reserve_gb',type=float,default=20.)
    parser.add_argument('--initial_pose',choices=['legacy','grid_center'],default='legacy')
    parser.add_argument('--compression',choices=['gzip','lzf'],default='gzip')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--continue_after_pilot_failure',action='store_true',
        help='Explicitly continue the full grid while preserving a failed pilot gate and labels')
    args=parser.parse_args()
    if args.num_envs<1 or args.reserve_gb<1:
        parser.error('Require positive environment count and disk reserve')
    directory=args.data_dir.resolve()
    manifest=load_manifest(args.split_manifest)
    order=collection_order(manifest)
    settings=dict(clearance_mm=args.clearance_mm,device=args.device,num_envs=args.num_envs,
        split_manifest_sha256=digest(manifest),reserve_gb=args.reserve_gb,reset_strategy='fresh_process',
        pilot_positions=32,collection_order=order,initial_pose=args.initial_pose,compression=args.compression)
    checkpoint=directory/'collection.json'
    if checkpoint.exists() and not args.resume:
        parser.error('Collection exists; use --resume')
    if args.resume and not checkpoint.exists():
        parser.error('No collection checkpoint to resume')
    if not checkpoint.exists() and directory.exists() and any(directory.iterdir()):
        parser.error('Choose a new data directory')
    directory.mkdir(parents=True,exist_ok=True)
    lock=directory/'RUNNING.lock'
    lock_fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644)
    os.write(lock_fd,str(os.getpid()).encode());os.close(lock_fd)
    child=None
    state=None
    folder=directory/f"dataset_c{args.clearance_mm:.2f}".replace('.','p')
    folder.mkdir(exist_ok=True)
    def save():
        rows=list(state['cases'].values())
        finished=[r for r in rows if r['status'] in ('success','task_failure')]
        elapsed=time.time()-state['started_unix_s']
        status=dict(state=state['state'],pid=os.getpid(),clearance_mm=args.clearance_mm,
            completed=len(finished),expected=289,success=sum(r['status']=='success' for r in rows),
            failures=sum(r['status']=='task_failure' for r in rows),pilot_gate=pilot_gate(state['cases'],order),
            continue_after_pilot_failure=state.get('continue_after_pilot_failure',False),
            train_success=sum(r['status']=='success' and r['grid_id'] in manifest['groups']['train'] for r in rows),
            val_success=sum(r['status']=='success' and r['grid_id'] in manifest['groups']['val'] for r in rows),
            active=state.get('active'),worker_progress=state.get('worker_progress'),
            elapsed_seconds=elapsed,estimated_remaining_seconds=(elapsed/len(finished)*(289-len(finished)) if finished else None),
            free_disk_gb=shutil.disk_usage(directory).free/1e9,updated_unix_s=time.time(),error=state.get('error'))
        atomic_json(checkpoint,state)
        atomic_json(directory/'status.json',status)
        atomic_json(folder/'manifest.json',dict(split='unassigned',clearance_mm=args.clearance_mm,expected=289,cases=rows))
    def stop_child():
        if child is not None and child.poll() is None:
            (Path(state['active']['absolute_directory'])/'STOP_REQUESTED').touch(exist_ok=True)
            try:child.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
    try:
        frozen,assets=source_hashes(),asset_hashes()
        if args.resume:
            state=json.loads(checkpoint.read_text())
            if state['settings']!=settings or state['assets']!=assets:
                raise RuntimeError('Assets/split/settings changed; refusing mixed-version resume')
            if state['sources']!=frozen:
                if not args.continue_after_pilot_failure:
                    raise RuntimeError('Source changed; explicit supervisor-only continuation required')
                allow_supervisor_revision(directory,state,frozen)
            if (directory/'STOP_REQUESTED').exists():
                raise RuntimeError('Remove the explicit STOP_REQUESTED marker before resuming')
            state.update(state='running',error=None,active=None)
        else:
            state=dict(state='running',started_unix_s=time.time(),settings=settings,sources=frozen,assets=assets,
                cases={grid:dict(case_id=folder.name+'/'+grid,grid_id=grid,clearance_mm=args.clearance_mm,status='pending') for grid in order},
                attempts=[],active=None)
            snapshot=directory/'source_snapshot';snapshot.mkdir()
            for name in LOCKED_FILES:
                target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
            shutil.copytree(ROOT/'assets',snapshot/'assets')
            shutil.copytree(args.split_manifest.parent,snapshot/'split_manifest')
            atomic_json(snapshot/'snapshot_manifest.json',dict(sources=frozen,assets=assets,settings=settings))
        state['continue_after_pilot_failure']=args.continue_after_pilot_failure
        if args.continue_after_pilot_failure:
            state.setdefault('pilot_continuation_authorization',dict(
                reason='User requested collecting the full 17x17 grid while deferring failed-expert investigation',
                created_unix_s=time.time(),original_gate=pilot_gate(state['cases'],order)))
        save()
        # Job boundaries preserve the pilot gate even with non-default batch sizes.
        chunks=[part[i:i+args.num_envs] for part in (order[:32],order[32:]) for i in range(0,len(part),args.num_envs)]
        points={p['grid_id']:p for p in manifest['points']}
        from dataset_v2 import inspect_episode
        expected_runtime=None
        for number,chunk in enumerate(chunks):
            if number>=len([order[:32][i:i+args.num_envs] for i in range(0,32,args.num_envs)]) and pilot_blocks_expansion(state['cases'],order,args.continue_after_pilot_failure):
                state.update(state='pilot_failed',error='Initial 32 positions did not all succeed; mass collection stopped')
                save();return
            remaining=[grid for grid in chunk if state['cases'][grid]['status']=='pending']
            if not remaining:continue
            if (directory/'STOP_REQUESTED').exists():
                state.update(state='stopped',error='Stop marker observed');save();return
            if source_hashes()!=frozen or asset_hashes()!=assets:
                raise RuntimeError('Locked collection source or assets changed')
            worst_batch=len(remaining)*1801*640*360*8
            if shutil.disk_usage(directory).free<args.reserve_gb*1e9+worst_batch:
                state.update(state='stopped_low_disk',error='Disk reserve plus worst-case batch space unavailable');save();return
            attempt=sum(a['batch']==number for a in state['attempts'])
            destination=folder/f'batch_{number:03d}_attempt_{attempt:02d}'
            log_path=destination.with_suffix('.log')
            command=[sys.executable,'-u',str(ROOT/'record_expert_data.py'),'--headless','--device',args.device,
                '--num_envs',str(len(remaining)),'--grid_ids',*remaining,'--clearance_mm',str(args.clearance_mm),
                '--reset_mode','simulation','--initial_pose',args.initial_pose,'--compression',args.compression,'--max_wall_seconds','3600',
                '--data_dir',str(destination),'--kit_args=--/renderer/multiGpu/enabled=false']
            record=dict(batch=number,attempt=attempt,grid_ids=remaining,absolute_directory=str(destination),
                command=command,started_unix_s=time.time(),state='running')
            state['attempts'].append(record);state['active']=record;save()
            print('[COLLECT START]',number,remaining,flush=True)
            requested_stop=False
            with log_path.open('x') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,start_new_session=True)
                record['worker_pid']=child.pid;save()
                while child.poll() is None:
                    try:
                        progress=json.loads((destination/'collection_summary.json').read_text())
                        state['worker_progress']={k:progress.get(k) for k in ('state','policy_ticks','completed_episodes','error')}
                    except (FileNotFoundError,json.JSONDecodeError):pass
                    if ((directory/'STOP_REQUESTED').exists() or shutil.disk_usage(directory).free<args.reserve_gb*1e9
                            or source_hashes()!=frozen or time.time()-record['started_unix_s']>3780):
                        requested_stop=True;stop_child();break
                    save();time.sleep(5)
                record['returncode']=child.wait();child=None
            summary=json.loads((destination/'collection_summary.json').read_text()) if (destination/'collection_summary.json').exists() else {}
            completed=0
            for entry in summary.get('episodes',[]):
                grid=entry['grid_id']
                if grid not in remaining or not entry.get('structure_valid'):continue
                path=(destination/entry['file']).resolve()
                if not path.is_relative_to(destination.resolve()):raise RuntimeError('Worker episode escapes its batch')
                _,fingerprint,runtime=inspect_episode(path,entry,points[grid],args.clearance_mm)
                if fingerprint!={k:frozen[k] for k in PRODUCERS}:raise RuntimeError('Worker collection source mismatch')
                if expected_runtime is None:expected_runtime=state.get('runtime_contract',runtime)
                if expected_runtime!=runtime:raise RuntimeError('Worker runtime/control settings changed')
                state['runtime_contract']=runtime
                case=state['cases'][grid]
                case.update(status='success' if entry['episode_success'] else 'task_failure',
                    episode_success=entry['episode_success'],structure_valid=True,transitions=entry['transitions'],
                    file=str(path.relative_to(folder)))
                completed+=1
            record.update(state='finished' if completed==len(remaining) else 'infrastructure_failure',completed=completed,finished_unix_s=time.time())
            state['active']=None;save()
            print('[COLLECT END]',number,completed,'/',len(remaining),flush=True)
            if requested_stop:
                state.update(state='stopped',error='Stop request, source change, disk floor or deadline');save();return
            if completed!=len(remaining):
                state.update(state='infrastructure_failure',error='Incomplete batch retained; explicit resume required');save();return
        state.update(state='completed',error=None);save()
    except BaseException as error:
        if state is not None:
            state.update(state='error',error=str(error));save()
        raise
    finally:
        stop_child()
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    main()
