"""Collect only uncovered grids; preserve every failed attempt and version."""
import argparse,json,os,shutil,subprocess,sys,time,traceback,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from collect_dataset import source_hashes,asset_hashes,PRODUCERS
from dataset_v2 import inspect_episode
from grid_splits import load_manifest

def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}

def save(p,data):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(data,indent=2)+'\n');q.replace(p)

def tag(value):return f'{value:.2f}'.replace('.','p')

def owned(pid,directory,script='record_expert_data.py'):
    if not pid:return False
    try:
        proc=Path(f'/proc/{pid}');cmd=proc.joinpath('cmdline').read_bytes()
        return script.encode() in cmd and str(directory).encode() in cmd and proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except OSError:return False

def memory():
    try:
        q=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        if q.returncode:return None
        return {int(x.split(',')[0]):int(x.split(',')[1]) for x in q.stdout.strip().splitlines()}
    except (OSError,subprocess.TimeoutExpired):return None

def initialize(out,max_attempts):
    baseline={};cases={};repaired=read(ROOT/'outputs/recollections_failed_grids_20261114_001/replacement_manifest.json')
    for value in (1.,.5,.25,.1):
        label=f'{value:.2f}';folder=ROOT/f'data/c{tag(value)}_warning_center_checkerboard_20261113_001';old=read(folder/'collection.json')
        if len(old.get('cases',{}))!=289:raise RuntimeError('Missing original289-case manifest')
        data=folder/f'dataset_c{tag(value)}';base={}
        for case in old['cases'].values():
            if case['status']=='success':base[case['grid_id']]={'file':str(data/case['file']),'origin':'original_success'}
        for row in repaired.get('replacements',[]):
            if row['clearance_mm']==value:
                file=Path(row['replacement']['file']);assert file.exists() and row['replacement']['success']
                base[row['grid_id']]={'file':str(file),'origin':'previous_successful_recollection'}
        baseline[label]=base
        for grid in old['settings']['collection_order']:
            if grid not in base:
                key=label+'/'+grid;cases[key]={'clearance_mm':value,'grid_id':grid,'state':'queued','task_attempts':0,'infrastructure_attempts':0,'history':[]}
    return {'state':'running','pid':os.getpid(),'started_unix_s':time.time(),'max_attempts':max_attempts,
        'sources':source_hashes(),'assets':asset_hashes(),'baseline':baseline,'cases':cases,'jobs':[],
        'runtime_by_clearance':{},'data_root':str(ROOT/'data/collection_completion_v4_20261114_001'),
        'original_successes_retained':sum(len(x) for x in baseline.values()),'device_lanes':['cuda:0','cuda:1'],
        'note':'V4 independent patches; success coverage and per-attempt failure rate are separate; no original relabeling'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output_dir',type=Path,default=ROOT/'outputs/collection_completion_v4_20261114_001');p.add_argument('--resume',action='store_true');p.add_argument('--max_attempts',type=int,default=3);args=p.parse_args()
    if args.max_attempts<1:p.error('max_attempts must be positive')
    out=args.output_dir.resolve();path=out/'status.json';children={};stopping_since=None
    if args.resume:
        s=read(path)
        if not s:raise RuntimeError('No checkpoint')
        if owned(s.get('pid'),out,'complete_missing_collection.py'):raise RuntimeError('Supervisor still active')
        if s['sources']!=source_hashes() or s['assets']!=asset_hashes():raise RuntimeError('Frozen source/assets changed')
        s.update(pid=os.getpid(),state='running',error=None)
    else:
        out.mkdir(parents=True,exist_ok=False);s=initialize(out,args.max_attempts)
        snapshot=out/'source_snapshot';snapshot.mkdir()
        for name in s['sources']:
            q=snapshot/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,q)
        shutil.copy2(Path(__file__),snapshot/Path(__file__).name)
        save(snapshot/'manifest.json',{'sources':s['sources'],'assets':s['assets']})
    points={x['grid_id']:x for x in load_manifest()['points']}
    def publish():
        coverage={label:dict(rows) for label,rows in s['baseline'].items()}
        for key,case in s['cases'].items():
            if case['state']=='success':coverage[f"{case['clearance_mm']:.2f}"][case['grid_id']]={'file':case['selected_file'],'origin':'new_completion','attempts':case['task_attempts']}
        s['coverage_by_clearance']={k:{'accepted_grid_positions':len(v),'expected':289,'remaining':289-len(v)} for k,v in coverage.items()}
        s['target_positions']=len(s['cases']);s['completed_target']=sum(c['state']=='success' for c in s['cases'].values())
        s['attempt_failures']=sum(h['outcome']=='task_failure' for c in s['cases'].values() for h in c['history'])
        s['active_workers']=[{k:j.get(k) for k in ('id','pid','device','clearance_mm','grid_ids','data_dir','worker_progress')} for j in s['jobs'] if j['state']=='running']
        s.update(updated_unix_s=time.time(),free_disk_gb=shutil.disk_usage(ROOT).free/1e9)
        save(path,s);save(out/'coverage_manifest.json',{'schema':'yam_explicit_mixed_source_completion_v1','acceptance_policy':'V4 task success with geometry warning','datasets':coverage,'note':'Provenance index; original files unchanged; not legacy single-source loader manifest'})
    def ingest(job):
        folder=Path(job['data_dir']);summary=read(folder/'collection_summary.json');manifest=read(folder/'manifest.json')
        entries={e['file']:e for e in [*summary.get('episodes',[]),*manifest.get('episodes',[])]}
        handled=set()
        for entry in entries.values():
            grid=entry['grid_id'];key=f"{job['clearance_mm']:.2f}/"+grid
            if key not in job['case_keys'] or not entry.get('structure_valid'):continue
            file=(folder/entry['file']).resolve()
            if not file.is_relative_to(folder):raise RuntimeError('Episode path escapes batch')
            _,fingerprint,runtime=inspect_episode(file,entry,points[grid],job['clearance_mm'])
            if fingerprint!={k:s['sources'][k] for k in PRODUCERS}:raise RuntimeError('Producer fingerprint changed')
            label=f"{job['clearance_mm']:.2f}";expected=s['runtime_by_clearance'].setdefault(label,runtime)
            if runtime!=expected:raise RuntimeError('Physical/control contract changed within completion clearance')
            case=s['cases'][key]
            if key in handled:continue
            success=bool(entry['episode_success']);case['task_attempts']+=1
            case['history'].append({'job_id':job['id'],'file':str(file),'outcome':'success' if success else 'task_failure'})
            if success:case.update(state='success',selected_file=str(file))
            else:case['state']='queued' if case['task_attempts']<s['max_attempts'] else 'failed_exhausted'
            handled.add(key)
        for key in job['case_keys']:
            if key in handled:continue
            case=s['cases'][key];case['infrastructure_attempts']+=1
            case['history'].append({'job_id':job['id'],'outcome':'infrastructure_incomplete','data_dir':str(folder)})
            case['state']='queued' if case['infrastructure_attempts']<3 else 'blocked_infrastructure'
        job.update(state='finished',published_episodes=len(handled),finished_unix_s=time.time())
    try:
        publish()
        while True:
            source_ok=source_hashes()==s['sources']
            stopping=(out/'STOP_REQUESTED').exists() or shutil.disk_usage(ROOT).free/1e9<30 or not source_ok
            if stopping and stopping_since is None:stopping_since=time.time()
            for job in s['jobs']:
                if job['state']!='running':continue
                child=children.get(job['id']);live=child.poll() is None if child else owned(job.get('pid'),job['data_dir'])
                folder=Path(job['data_dir']);summary=read(folder/'collection_summary.json')
                job['worker_progress']={k:summary.get(k) for k in ('state','policy_ticks','completed_episodes','error')}
                if live:
                    if stopping:(folder/'STOP_REQUESTED').touch(exist_ok=True)
                    # Fresh-process deadline also handles simulator shutdown hangs.
                    if time.time()-job['started_unix_s']>3780:
                        (folder/'STOP_REQUESTED').touch(exist_ok=True)
                        if time.time()-job['started_unix_s']>3900:
                            os.kill(job['pid'],9)
                else:
                    job['returncode']=child.returncode if child else None;ingest(job);children.pop(job['id'],None)
            if not stopping:
                available=memory();s['gpu_query_healthy']=available is not None
                if available is None:s['gpu_query_note']='Telemetry unavailable; existing workers monitored, new launches wait'
                else:
                    s.pop('gpu_query_note',None)
                    for device in s['device_lanes']:
                        if any(j['state']=='running' and j['device']==device for j in s['jobs']):continue
                        gpu=int(device[-1])
                        if available[gpu]<12000:continue
                        queued=[(k,c) for k,c in s['cases'].items() if c['state']=='queued']
                        if not queued:continue
                        # Finish the single0.25mm hole first; GPU0 then joins0.10mm.
                        key,first=queued[0];value=first['clearance_mm'];selected=[(k,c) for k,c in queued if c['clearance_mm']==value][:4]
                        worst=len(selected)*1801*640*360*8
                        if shutil.disk_usage(ROOT).free<30e9+worst:continue
                        number=len(s['jobs']);folder=Path(s['data_root'])/f'c{tag(value)}'/f'batch_{number:04d}_{device[-1]}'
                        folder.parent.mkdir(parents=True,exist_ok=True);log=out/f'batch_{number:04d}.log'
                        grids=[c['grid_id'] for _,c in selected]
                        command=[sys.executable,'-u',str(ROOT/'record_expert_data.py'),'--headless','--device',device,'--num_envs',str(len(selected)),'--grid_ids',*grids,'--clearance_mm',str(value),'--initial_pose','grid_center','--compression','lzf','--max_wall_seconds','3600','--data_dir',str(folder),'--kit_args=--/renderer/multiGpu/enabled=false']
                        job={'id':number,'state':'running','device':device,'clearance_mm':value,'grid_ids':grids,'case_keys':[k for k,_ in selected],'data_dir':str(folder),'command':command,'started_unix_s':time.time()}
                        for k,c in selected:c['state']='running'
                        s['jobs'].append(job);publish()
                        with log.open('x') as stream:child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                        job['pid']=child.pid;children[number]=child;available[gpu]-=10000;publish()
            active=any(j['state']=='running' for j in s['jobs']);queued=any(c['state']=='queued' for c in s['cases'].values())
            if not active and (stopping or not queued):
                s['state']='stopped' if stopping else ('completed' if all(c['state']=='success' for c in s['cases'].values()) else 'completed_with_unresolved');publish();break
            publish();time.sleep(5)
    except BaseException as error:
        s.update(state='error',error=str(error),traceback=traceback.format_exc());publish();raise
if __name__=='__main__':main()
