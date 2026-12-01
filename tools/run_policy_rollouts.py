"""Bounded queue consumer: explicit runs, fixed development32 or a requested 1–4 point subset."""
import argparse, copy, fcntl, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from grid_splits import load_manifest,digest

def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def aggregate(rows,expected):
    from rollout_metrics import summarize
    ids=[r['grid_id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected):raise ValueError('Missing or duplicate rollout positions')
    if any(r.get('state')!='completed' for r in rows):raise ValueError('Incomplete rollout rows')
    result={'all':summarize(rows),**{g:summarize([r for r in rows if r['group']==g]) for g in ('train','val')}}
    if len(expected)==9 and 'r08_c08' in expected:
        result.update(seen=summarize([r for r in rows if r['group']=='train' and r['grid_id']!='r08_c08']),central=summarize([r for r in rows if r['grid_id']=='r08_c08']),unseen=summarize([r for r in rows if r['group']=='val']))
    return result
def free_memory(device):
    try:
        result=subprocess.check_output(['nvidia-smi','--id='+device.split(':')[-1],'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
        return int(result.strip())
    except (OSError,ValueError,subprocess.SubprocessError):return 0

def terminate_worker_group(child,grace_seconds=15.):
    """Wait for the entire owned session, not just the python.sh wrapper."""
    def alive():
        try:os.killpg(child.pid,0);return True
        except ProcessLookupError:return False
    if not alive():
        child.wait();return False
    if child.pid==os.getpgrp():raise RuntimeError('Refusing to terminate the runner process group')
    try:os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:
        child.wait();return False
    deadline=time.monotonic()+grace_seconds
    while alive() and time.monotonic()<deadline:time.sleep(.05)
    if alive():
        try:os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    child.wait()
    return True

def worker(checkpoint,out,ids,args,stop):
    cmd=[str(ROOT/'tools/python_lab21.sh'),'-u',str(ROOT/'evaluate_policy.py'),'--headless','--device',args.device,
         '--checkpoint',str(checkpoint),'--output_dir',str(out),'--grid_ids',*ids,
         '--max_episode_seconds',str(args.episode_seconds),'--scope',args.scope,
         '--kit_args=--/renderer/multiGpu/enabled=false']
    cmd.extend(['--execution_horizon',str(getattr(args,'execution_horizon',8))])
    if getattr(args,'start_mode',None):cmd.extend(['--start_mode',args.start_mode])
    if getattr(args,'record_video',False):
        selected=getattr(args,'video_grid_ids',None)
        selected=ids if selected is None else [g for g in ids if g in selected]
        if selected:cmd.extend(['--record_video','--video_grid_ids',*selected])
    if getattr(args,'runtime_profile',None):
        cmd.extend(['--runtime_profile',args.runtime_profile,'--policy_device',args.device,'--render_device',args.device])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_suffix('.log').open('x') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        started=time.monotonic();finished=None;forced=False
        while child.poll() is None:
            report=read(out/'status.json')
            if report.get('state') in ('completed','error','stopped'):
                finished=finished or time.monotonic()
            shutdown=finished is not None and time.monotonic()-finished>20
            expired=time.monotonic()-started>args.worker_timeout
            if stop.exists() or shutdown or expired:
                terminate_worker_group(child);forced=True
                break
            time.sleep(2)
        # A wrapper can exit before an Isaac Sim descendant; never leave it orphaned.
        if terminate_worker_group(child,grace_seconds=3.):forced=True
    report=read(out/'status.json');report['worker_exit']={'returncode':child.returncode,'forced_shutdown':forced}
    save(out/'status.json',report)
    if report.get('state')!='completed':raise RuntimeError('Worker incomplete: '+str(out))
    if report.get('checkpoint_sha256')!=sha(checkpoint):raise RuntimeError('Worker checkpoint mismatch')
    return report['rows']

def process(request,args):
    run=request.parent.parent;r=read(request);split=load_manifest()
    expected=split['groups']['rollout_train']+split['groups']['rollout_val']
    if r.get('schema')=='yam_rollout_request_v2':
        expected=r.get('grid_ids',[])
        if r.get('scope')!='development_subset' or not 1<=len(expected)<=17 or len(set(expected))!=len(expected) or not set(expected)<=set(split['groups']['train']+split['groups']['val']):raise ValueError('Invalid bounded development subset')
    if r.get('grid_ids')!=expected or r.get('split_manifest_sha256')!=digest(split):raise ValueError('Request is not fixed development32 split')
    args=copy.copy(args)
    override=read(run/'rollout_runtime_override.json')
    if override.get('device') is not None:
        device=override['device']
        if not isinstance(device,str) or not device.startswith('cuda:') or not device.split(':',1)[1].isdigit():raise ValueError('Invalid rollout device override')
        args.device=device
    args.record_video=r.get('record_video',False);args.video_grid_ids=r.get('video_grid_ids');args.start_mode=r.get('start_mode')
    if args.video_grid_ids is not None and (len(set(args.video_grid_ids))!=len(args.video_grid_ids) or not set(args.video_grid_ids)<=set(expected)):raise ValueError('Invalid video subset')
    args.scope=r.get('scope',args.scope);args.runtime_profile=r.get('runtime_profile');args.execution_horizon=r.get('execution_horizon',8)
    checkpoint=Path(r['checkpoint']);fingerprint=sha(checkpoint)
    if r.get('checkpoint_sha256',fingerprint)!=fingerprint:raise ValueError('Checkpoint changed since request claim')
    out=run/'rollout_results'/request.stem;stop=run/'STOP_ROLLOUT_REQUESTED'
    r.update(state='running',checkpoint_sha256=fingerprint,runner_pid=os.getpid(),started_unix_s=time.time());save(request,r)
    rows=[]
    for offset in range(0,len(expected),args.batch_envs):
        ids=expected[offset:offset+args.batch_envs];batch=out/f'batch_{offset//args.batch_envs:02d}'
        existing=sorted(batch.glob('attempt_*/status.json'))
        completed=next((read(p) for p in existing if read(p).get('state')=='completed' and read(p).get('checkpoint_sha256')==fingerprint),None)
        if completed:rows.extend(completed['rows']);continue
        for attempt in range(len(existing),args.infra_attempts):
            gpu_lock=ROOT/'temp/locks'/('rollout_'+args.device.replace(':','_')+'.lock')
            gpu_lock.parent.mkdir(parents=True,exist_ok=True)
            try:
                with gpu_lock.open('a') as ownership:
                    while True:
                        if stop.exists():raise InterruptedError('Rollout stop requested')
                        try:fcntl.flock(ownership,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                        except BlockingIOError:time.sleep(3)
                    while free_memory(args.device)<args.min_free_mib:
                        if stop.exists():raise InterruptedError('Rollout stop requested')
                        time.sleep(5)
                    rows.extend(worker(checkpoint,batch/f'attempt_{attempt+1}',ids,args,stop));break
            except Exception:
                if stop.exists() or attempt+1==args.infra_attempts:raise
        else:raise RuntimeError('Infrastructure retry budget exhausted')
        save(out/'progress.json',dict(state='running',completed=len(rows),total=len(expected),rows=rows))
    summary=aggregate(rows,expected)
    result=dict(state='completed',epoch=int(request.stem.split('_')[-1]),checkpoint_sha256=fingerprint,
                split_manifest_sha256=digest(split),scope=args.scope,evaluation_device=args.device,rows=rows,summary=summary,success_definition=rows[0].get('success_definition','legacy_release_settle_v1'),finished_unix_s=time.time(),
                videos=[str(p.resolve()) for p in sorted(out.glob('batch_*/attempt_*/videos/*.mp4'))],
                evaluation_wall_seconds=time.time()-r['started_unix_s'])
    save(out/'summary.json',result)
    # Separate event stream avoids simultaneous writes into the trainer's JSONL.
    events=run/'rollout_metrics.jsonl'
    prior=[json.loads(x) for x in events.read_text().splitlines()] if events.exists() else []
    if not any(x['epoch']==result['epoch'] and x['checkpoint_sha256']==fingerprint for x in prior):
        with events.open('a') as stream:stream.write(json.dumps({k:v for k,v in result.items() if k!='rows'})+'\n')
    r.update(state='completed',result=str(out/'summary.json'),finished_unix_s=time.time());save(request,r)
    if args.wandb:
        result=subprocess.run([str(ROOT/'tools/python_lab21.sh'),str(ROOT/'tools/wandb_rollouts.py'),'--run_dir',str(run)],cwd=ROOT)
        r['wandb_state']='synced' if result.returncode==0 else 'sync_error';save(request,r)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dirs',type=Path,nargs='+',required=True);p.add_argument('--watch',action='store_true')
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch_envs',type=int,default=4)
    p.add_argument('--min_free_mib',type=int,default=12000);p.add_argument('--episode_seconds',type=float,default=32)
    p.add_argument('--worker_timeout',type=float,default=3600);p.add_argument('--infra_attempts',type=int,default=2)
    p.add_argument('--scope',default='development_32');p.add_argument('--wandb',action='store_true');args=p.parse_args()
    if not 1<=args.batch_envs<=9 or args.infra_attempts<1:p.error('Invalid batch/retry bound')
    locks=[]
    try:
        for run in args.run_dirs:
            run=run.resolve();run.mkdir(parents=True,exist_ok=True)
            lock=run/'rollout_runner.lock';fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            os.write(fd,str(os.getpid()).encode());os.close(fd);locks.append(lock)
        while True:
            for run in args.run_dirs:
                if (run/'STOP_ROLLOUT_REQUESTED').exists():continue
                for request in sorted((run/'rollout_requests').glob('epoch_*.json')):
                    if read(request).get('state') not in ('pending_runner','running'):continue
                    try:process(request,args)
                    except Exception as error:
                        r=read(request);r.update(state='error',error=str(error));save(request,r)
                        print(str(request)+': '+str(error),flush=True)
            if not args.watch:break
            terminal=('completed','completed_smoke','stopped','error')
            if all(read(r/'status.json').get('state') in terminal and not any(read(p).get('state') in ('pending_runner','running') for p in (r/'rollout_requests').glob('epoch_*.json')) for r in args.run_dirs):break
            if all((r/'STOP_ROLLOUT_REQUESTED').exists() for r in args.run_dirs):break
            time.sleep(5)
    finally:
        for lock in locks:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
