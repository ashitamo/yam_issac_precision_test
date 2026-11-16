"""Resumable all-clearance replay and failed-position-only recollection campaign."""
import argparse,hashlib,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def read(path):
 try:return json.loads(path.read_text())
 except (OSError,ValueError):return {}
def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(path)
def key(value,grid):return f'{value:.2f}/{grid}'
def contract(meta):return hashlib.sha256(json.dumps(dict(config=meta['environment_config'],robot=meta['robot_config'],servo=meta['servo_period_s'],physics=meta['physics_dt_s']),sort_keys=True).encode()).hexdigest()
def validate_inventory(inventory):
 expected={f'r{r:02d}_c{c:02d}' for r in range(17) for c in range(17)};seen={v:set() for v in (1.,.5,.25,.1)}
 for group in inventory.get('groups',[]):
  value=group['clearance_mm']
  if value not in seen or not group.get('cases'):raise ValueError('Invalid inventory group')
  for case in group['cases']:
   if case['grid_id'] not in expected or case['grid_id'] in seen[value]:raise ValueError('Duplicate or invalid grid')
   seen[value].add(case['grid_id'])
 if any(ids!=expected for ids in seen.values()):raise ValueError('Require all289 grids at each of four clearances')
 return {key(value,grid) for value,ids in seen.items() for grid in ids}

def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
 except (OSError,TypeError):return False

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--batch_envs',type=int,default=128);p.add_argument('--collection_envs',type=int,default=32);p.add_argument('--workers',type=int,default=2);p.add_argument('--repair_cases',nargs='+');p.add_argument('--repair_profile',choices=['centered_insert_v1'],default='centered_insert_v1');p.add_argument('--repair_reason');p.add_argument('--resume',action='store_true');a=p.parse_args()
 if a.repair_cases and (not a.resume or not a.repair_reason):p.error('Repair requires resume and an explicit diagnosis')
 if not 1<=a.batch_envs<=256 or not 1<=a.collection_envs<=64 or not 1<=a.workers<=4:p.error('Invalid bounded batch size')
 out=a.output_dir.resolve();inventory=read(out/'inventory.json');inventory_keys=validate_inventory(inventory);children={};path=out/'status.json'
 if a.resume:
  s=read(path)
  if not s:raise RuntimeError('Missing campaign checkpoint')
  if set(s['cases'])!=inventory_keys:raise ValueError('Campaign checkpoint differs from original inventory')
  if alive(s.get('pid')):raise RuntimeError('Campaign still active')
  s.update(pid=os.getpid(),state='running',error=None,batch_envs=a.batch_envs,collection_envs=a.collection_envs,worker_slots=a.workers);s.pop('traceback',None)
  for name in a.repair_cases or []:
   case=s['cases'].get(name)
   if not case or case['state'] not in ('needs_expert_fix','needs_replay_fix'):raise ValueError('Repair only actual failed cases: '+name)
   case['history'].append(dict(kind='engineering_repair_requested',profile=a.repair_profile,reason=a.repair_reason,expert_sha256=hashlib.sha256((ROOT/'env_expert.py').read_bytes()).hexdigest(),requested_unix_s=time.time()))
   case.update(state='recollect_pending',expert_profile=a.repair_profile)

 else:
  if path.exists():raise RuntimeError('Use --resume')
  s=dict(state='running',pid=os.getpid(),started_unix_s=time.time(),batch_envs=a.batch_envs,collection_envs=a.collection_envs,worker_slots=a.workers,runtime_profile='fast_cpu16',cases={},jobs=[],sources={})
  for g in inventory['groups']:
   for c in g['cases']:s['cases'][key(g['clearance_mm'],c['grid_id'])]=dict(c,clearance_mm=g['clearance_mm'],state='replay_pending',history=[])
  for g in sorted(inventory['groups'],key=lambda g:({.5:0,.1:1,.25:2,1.:3}[g['clearance_mm']],g['contract_sha256'])):
   rows=sorted(g['cases'],key=lambda c:c['grid_id'])
   for offset in range(0,len(rows),a.batch_envs):
    cs=rows[offset:offset+a.batch_envs];s['jobs'].append(dict(id=len(s['jobs']),kind='replay_original',state='queued',clearance_mm=g['clearance_mm'],contract_sha256=g['contract_sha256'],cases=cs))
  # Reuse precisely the matching CPU128 benchmark, not CPU/GPU mixed acceptance.
  bench=out/'benchmarks/cpu128';request=read(out/'cpu128_request.json')
  for j in s['jobs']:
   if j['clearance_mm']==request.get('clearance_mm') and j['cases']==request.get('cases'):
    j.update(state='external_benchmark',directory=str(bench),lane=0,started_unix_s=time.time());break
 def publish():
  counts={};coverage={}
  for label in ('1.00','0.50','0.25','0.10'):
   rows=[c for c in s['cases'].values() if f"{c['clearance_mm']:.2f}"==label];states={}
   for c in rows:states[c['state']]=states.get(c['state'],0)+1
   counts[label]=dict(expected=289,states=states,verified=sum(c['state'].startswith('verified_') for c in rows))
   coverage[label]={c['grid_id']:dict(file=c.get('selected_file',c['file']),origin=c['state'],validation=c.get('validation')) for c in rows if c['state'].startswith('verified_')}
  s.update(updated_unix_s=time.time(),by_clearance=counts,verified_total=sum(v['verified'] for v in counts.values()),total=1156,free_disk_gb=shutil.disk_usage(ROOT).free/1e9)
  durations=[j['wall_s']/len(j['cases']) for j in s['jobs'] if j.get('wall_s') and j['kind']=='replay_original']
  if durations:s['estimated_original_replay_remaining_s']=sum(c['state'] in ('replay_pending','replay_running') for c in s['cases'].values())*sum(durations)/len(durations)/a.workers
  save(path,s);save(out/'coverage_manifest.json',dict(schema='yam_replay_verified_explicit_sources_v1',runtime_profile='fast_cpu16',datasets=coverage,original_manifest=inventory['source_manifest'],note='Only verified entries published; original labels unchanged; explicit mixed source index, not legacy loader manifest'))
 def make_replay(kind,rows,value):
  import h5py
  groups={}
  for c in rows:
   with h5py.File(c['file'],'r') as f:meta=json.loads(f.attrs['metadata_json'])
   groups.setdefault(contract(meta),[]).append(c)
  for con,cs in groups.items():
   for lo in range(0,len(cs),a.batch_envs):s['jobs'].append(dict(id=len(s['jobs']),kind=kind,state='queued',clearance_mm=value,contract_sha256=con,cases=cs[lo:lo+a.batch_envs]))
 def ingest(j,report):
  if j['kind'].startswith('replay'):
   if report.get('state')!='completed' or len(report.get('rows',[]))!=len(j['cases']):raise RuntimeError('Incomplete replay worker '+str(j['id']))
   for row in report['rows']:
    c=s['cases'][key(j['clearance_mm'],row['grid_id'])];c['history'].append(dict(kind=j['kind'],job_id=j['id'],result=row));c['validation']=str(Path(j['directory'])/'status.json')
    if row['task_success']:c.update(state='verified_original' if j['kind']=='replay_original' else 'verified_replacement',selected_file=row['source_file'])
    else:c['state']='recollect_pending' if j['kind']=='replay_original' else 'needs_replay_fix'
  else:
   entries={e['grid_id']:e for e in report.get('episodes',[]) if e.get('structure_valid')};replay=[]
   for original in j['cases']:
    c=s['cases'][key(j['clearance_mm'],original['grid_id'])];entry=entries.get(c['grid_id'])
    if entry is None:raise RuntimeError('Missing complete collection episode '+c['grid_id'])
    file=str((Path(j['directory'])/entry['file']).resolve());c['history'].append(dict(kind='recollect',job_id=j['id'],file=file,episode_success=entry['episode_success']));c['replacement_file']=file
    if entry['episode_success']:c['state']='replacement_replay_pending';replay.append(dict(grid_id=c['grid_id'],file=file))
    else:c['state']='needs_expert_fix'
   if replay:make_replay('replay_replacement',replay,j['clearance_mm'])
  j.update(state='completed',finished_unix_s=time.time(),wall_s=report.get('wall_s',time.time()-j['started_unix_s']))
 def launch(j,lane):
  if j['kind']=='recollect' and shutil.disk_usage(ROOT).free<40e9:raise RuntimeError('Less than40GB free; preserve existing data')
  dest=(ROOT/'data/replay_repair_20261116_001'/f'job_{j["id"]:04d}') if j['kind']=='recollect' else out/'replays'/f'job_{j["id"]:04d}'
  j.update(directory=str(dest),lane=lane,state='running',started_unix_s=time.time());log=out/'logs'/f'job_{j["id"]:04d}.log';log.parent.mkdir(exist_ok=True)
  grids=[c['grid_id'] for c in j['cases']]
  if j['kind']=='recollect':
   cmd=[str(ROOT/'tools/python_lab21.sh'),'-u',str(ROOT/'record_expert_data.py'),'--headless','--device','cpu','--runtime_profile','fast_cpu16','--expert_profile',j.get('expert_profile','nominal'),'--render_device',f'cuda:{lane%2}','--num_envs',str(len(grids)),'--grid_ids',*grids,'--clearance_mm',str(j['clearance_mm']),'--initial_pose','grid_center','--compression','lzf','--max_wall_seconds','3600','--data_dir',str(dest)]
  else:
   request=out/'requests'/f'job_{j["id"]:04d}.json';save(request,{k:j[k] for k in ('clearance_mm','contract_sha256','cases')})
   cmd=[str(ROOT/'tools/python_lab21.sh'),'-u',str(ROOT/'tools/replay_batch.py'),'--headless','--device','cpu','--solver_iterations','16','--request',str(request),'--output_dir',str(dest)]
  cmd+=['--kit_args=--/renderer/multiGpu/enabled=false --/persistent/physics/numThreads=8'];j['command']=cmd
  j['source_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('env_yam.py','env_expert.py','env_config.py','record_expert_data.py','tools/replay_batch.py')}
  with log.open('x') as stream:child=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
  children[j['id']]=child;j['pid']=child.pid
  for row in j['cases']:s['cases'][key(j['clearance_mm'],row['grid_id'])]['state']='recollect_running' if j['kind']=='recollect' else ('replay_running' if j['kind']=='replay_original' else 'replacement_replay_running')
 try:
  publish()
  while True:
   stop=(out/'STOP_REQUESTED').exists()
   for j in s['jobs']:
    if j['state'] not in ('running','external_benchmark'):continue
    directory=Path(j['directory']);report=read(directory/('collection_summary.json' if j['kind']=='recollect' else 'status.json'));j['progress']={k:report.get(k) for k in ('state','tick','total_ticks','wall_s','policy_ticks','completed_episodes','error')}
    child=children.get(j['id']);live=child.poll() is None if child else alive(j.get('pid'))
    if report.get('state') in ('completed','error','stopped'):j.setdefault('terminal_seen_unix_s',time.time())
    if j['state']=='external_benchmark':
     if report.get('state')=='completed':ingest(j,report)
     elif report.get('state') in ('error','stopped'):raise RuntimeError('Benchmark incomplete: '+str(report.get('error')))
     continue
    if live:
     if stop:(directory/'STOP_REQUESTED').touch(exist_ok=True)
     if time.time()-j['started_unix_s']>3900 or (j.get('terminal_seen_unix_s') and time.time()-j['terminal_seen_unix_s']>20):
      os.killpg(j['pid'],signal.SIGTERM)
     continue
    complete_task_outcomes = j['kind']=='recollect' and {e['grid_id'] for e in report.get('episodes',[]) if e.get('structure_valid')}=={c['grid_id'] for c in j['cases']}
    if report.get('state')=='error' and not complete_task_outcomes:raise RuntimeError('Worker error '+str(j['id'])+': '+str(report.get('error')))
    ingest(j,report);children.pop(j['id'],None)
   if not stop:
    for lane in range(a.workers):
     if any(j['state'] in ('running','external_benchmark') and j['lane']==lane for j in s['jobs']):continue
     # Verify repaired episodes promptly while the other lane continues originals.
     queued_replacement=next((j for j in s['jobs'] if j['state']=='queued' and j['kind']=='replay_replacement'),None)
     if queued_replacement:launch(queued_replacement,lane);continue
     pending=[c for c in s['cases'].values() if c['state']=='recollect_pending']
     if pending and (not any(j['state']=='running' and j['kind']=='recollect' for j in s['jobs']) or not any(j['state']=='queued' and j['kind']=='replay_original' for j in s['jobs'])):
      value=pending[0]['clearance_mm'];profile=pending[0].get('expert_profile','nominal');cs=[dict(grid_id=c['grid_id'],file=c['file']) for c in pending if c['clearance_mm']==value and c.get('expert_profile','nominal')==profile][:a.collection_envs]
      j=dict(id=len(s['jobs']),kind='recollect',state='queued',clearance_mm=value,expert_profile=profile,cases=cs);s['jobs'].append(j);launch(j,lane);continue
     queued=next((j for j in s['jobs'] if j['state']=='queued'),None)
     if queued:launch(queued,lane)
   active=any(j['state'] in ('running','external_benchmark','queued') for j in s['jobs']);pending=any(c['state']=='recollect_pending' for c in s['cases'].values())
   if not active and not pending:
    unresolved=[k for k,c in s['cases'].items() if not c['state'].startswith('verified_')];s.update(state='needs_engineering_fix' if unresolved else 'completed',unresolved=unresolved,finished_unix_s=time.time());publish();break
   if stop and not any(j['state']=='running' for j in s['jobs']):s['state']='stopped';publish();break
   publish();time.sleep(3)
 except BaseException as error:
  s.update(state='error',error=str(error),traceback=traceback.format_exc());publish();raise
if __name__=='__main__':main()
