"""Durable two-clearance direct-expert campaign; explicit grid cases and bounded retries."""
import sys,json,time,hashlib,os,fcntl,subprocess,shutil,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.run_policy_rollouts import save,read,terminate_worker_group,free_memory

def main():
 p=argparse.ArgumentParser();p.add_argument('--data_dir',type=Path,required=True);p.add_argument('--num_envs',type=int,default=32);p.add_argument('--device',default='cuda:0');p.add_argument('--recorder',default='record_expert_data.py');p.add_argument('--clearances',nargs='+',type=float,default=[.5,1.]);p.add_argument('--resume',action='store_true');a=p.parse_args();root=a.data_dir.resolve();root.mkdir(parents=True,exist_ok=True)
 lock=(root/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 files=list(dict.fromkeys([a.recorder,'record_expert_data.py','expert_grasped_start.py','env_config.py','env_yam.py','env_expert.py','env_dataset.py','env_task.py','robot_yam.py','env_workspace_grid.py']))
 sources={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files};grids=[f'r{r:02d}_c{c:02d}' for r in range(17) for c in range(17)]
 statefile=root/'campaign.json'
 if statefile.exists():
  if not a.resume:raise RuntimeError('Existing campaign;use --resume')
  state=read(statefile)
  state.update(state='collecting',error=None)
  if state['sources']!=sources:raise RuntimeError('Collection source changed;refuse mixed versions')
 else:
  state=dict(state='collecting',started_unix_s=time.time(),sources=sources,num_envs=a.num_envs,cases={f'{c:.2f}/{g}':dict(grid_id=g,clearance_mm=c,status='pending',task_failures=0) for c in a.clearances for g in grids})
 def publish():
  save(statefile,state)
  progress={}
  for c in a.clearances:
   tag=f'c{c:.2f}'.replace('.','p');folder=root/('dataset_'+tag);folder.mkdir(exist_ok=True);cases=[state['cases'][f'{c:.2f}/{g}'] for g in grids]
   save(folder/'manifest.json',dict(split='unassigned',clearance_mm=c,expected=289,cases=cases))
   progress[tag]=dict(success=sum(x['status']=='success' for x in cases),failed=sum(x['status']=='task_failure' for x in cases),pending=sum(x['status']=='pending' for x in cases),ready=all(x['status']=='success' for x in cases))
  save(root/'status.json',dict(state=state['state'],pid=os.getpid(),active=state.get('active'),clearances=progress,elapsed_s=time.time()-state['started_unix_s'],updated_unix_s=time.time(),error=state.get('error')))
 child=None
 try:
  publish()
  # Earlier four-point1mm smoke gate catches a clearance-specific initial-grasp issue.
  smoke=ROOT/'temp/direct_grid150_20261118/c1p00_smoke/collection_summary.json'
  while read(smoke).get('state') not in ('completed','error'):time.sleep(3)
  if read(smoke).get('success_count')!=4:raise RuntimeError('1mm smoke gate failed')
  for c in a.clearances:
   folder=root/('dataset_c'+f'{c:.2f}'.replace('.','p'))
   for job,start in enumerate(range(0,289,a.num_envs)):
    ids=grids[start:start+a.num_envs];attempt=0;infra_errors=0
    while True:
     if any(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=sources[f] for f in files):raise RuntimeError('Collection source changed during campaign')
     if (root/'STOP_REQUESTED').exists():raise InterruptedError('Campaign stopped')
     if shutil.disk_usage(root).free<40*1024**3:raise RuntimeError('Disk reserve below40GiB')
     remaining=[g for g in ids if state['cases'][f'{c:.2f}/{g}']['status']!='success'
                and state['cases'][f'{c:.2f}/{g}']['task_failures']<3]
     if not remaining:break
     worker=folder/f'batch_{job:03d}_attempt_{attempt:02d}'
     if worker.exists():
      # Recover finished worker outputs after a supervisor/container interruption.
      previous=read(worker/'collection_summary.json')
      if previous.get('state') in ('completed','error') and previous.get('episodes'):
       for entry in previous['episodes']:
        case=state['cases'][f"{c:.2f}/{entry['grid_id']}"]
        if entry['episode_success'] and case['status']!='success':case.update(entry,status='success',file=str((worker/entry['file']).relative_to(folder)))
       publish()
      attempt+=1;continue
     while free_memory(a.device)<10000:
      state['active']=dict(clearance_mm=c,job=job,state='waiting_gpu_memory');publish();time.sleep(5)
      if (root/'STOP_REQUESTED').exists():raise InterruptedError('Campaign stopped')
     cmd=[str(ROOT/'tools/python_lab21.sh'),'-u',str(ROOT/a.recorder),'--headless','--device',a.device,'--runtime_profile','fast_cpu16','--expert_profile','grasped_direct_v4','--initial_pose','grid_center','--clearance_mm',str(c),'--num_envs',str(len(remaining)),'--grid_ids',*remaining,'--data_dir',str(worker),'--max_wall_seconds','900','--kit_args=--/renderer/multiGpu/enabled=false']
     state['active']=dict(clearance_mm=c,job=job,attempt=attempt,grid_ids=remaining,worker=str(worker));publish()
     with worker.with_suffix('.log').open('w') as log:
      child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);begin=time.time();finished=None
      while child.poll() is None:
       r=read(worker/'collection_summary.json');state['active']['worker_progress']={k:r.get(k) for k in ['state','policy_ticks','completed_episodes']};publish()
       if r.get('state') in ('completed','error'):finished=finished or time.time()
       if time.time()-begin>1200 or (finished and time.time()-finished>20) or (root/'STOP_REQUESTED').exists():terminate_worker_group(child);break
       time.sleep(3)
      terminate_worker_group(child,grace_seconds=3.);child=None
     result=read(worker/'collection_summary.json')
     if result.get('state') not in ('completed','error') or not result.get('episodes'):
      infra_errors+=1
      if infra_errors>=3:raise RuntimeError('Repeated worker infrastructure failures: '+str(worker))
      attempt+=1;continue
     for entry in result['episodes']:
      case=state['cases'][f"{c:.2f}/{entry['grid_id']}"];failures=case['task_failures']+int(not entry['episode_success']);case.update(entry,status='success' if entry['episode_success'] else 'task_failure',task_failures=failures,file=str((worker/entry['file']).relative_to(folder)))
     publish();print(f'{c:.2f}mm job{job} '+str(sum(x['status']=='success' for x in state['cases'].values()))+'/578',flush=True);attempt+=1
  unresolved=[key for key,case in state['cases'].items() if case['status']!='success']
  if unresolved:
   raise RuntimeError('Unresolved expert points after collecting all other points: '+', '.join(unresolved))
  state.update(state='completed',active=None,finished_unix_s=time.time());publish()
 except BaseException as e:
  state.update(state='stopped' if isinstance(e,InterruptedError) else 'error',error=repr(e));publish();raise
 finally:
  if child is not None:terminate_worker_group(child)
  lock.close()
if __name__=='__main__':main()
