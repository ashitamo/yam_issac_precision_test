"""Adopt existing jobs and collect multiple clearances with VRAM headroom."""
import argparse,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from run_clearance_campaigns import read,save,alive,tag,audit_dataset
from collect_dataset import source_hashes,asset_hashes

def owned(pid,token,path):
    if not alive(pid):return False
    try:
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
        return token.encode() in cmd and str(path).encode() in cmd
    except OSError:return False

def free_vram():
    r=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
    if r.returncode:raise RuntimeError('Unable to query GPU memory')
    return {int(line.split(',')[0]):int(line.split(',')[1]) for line in r.stdout.strip().splitlines()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output_dir',type=Path,required=True);args=p.parse_args()
    out=args.output_dir.resolve();path=out/'status.json';s=read(path)
    if alive(s.get('pid')):raise RuntimeError('Previous pipeline supervisor is alive')
    s.update(pid=os.getpid(),state='running',mode='parallel_clearances',max_training_pairs=4,
        parallel_collection_assignment={'1.00':'cuda:0','0.25':'cuda:0','0.10':'cuda:1'},
        parallel_transition_unix_s=time.time())
    children={}
    def write():
        s['active_collections']=[i for i,x in enumerate(s['items']) if x['collection_state']=='running']
        s['active_trainings']=[i for i,x in enumerate(s['items']) if x['training_state']=='running']
        s['active_collection']=next(iter(s['active_collections']),None)
        s['active_training']=next(iter(s['active_trainings']),None)
        s.update(updated_unix_s=time.time(),free_disk_gb=shutil.disk_usage(ROOT).free/1e9);save(path,s)
    def spawn(command,log):
        with log.open('x') as f:
            return subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    try:
        while True:
            stopping=(out/'STOP_REQUESTED').exists();floor=shutil.disk_usage(ROOT).free/1e9<30
            s['disk_floor_reached']=floor
            for i,item in enumerate(s['items']):
                for lane in ('collection','training'):
                    if item[lane+'_state']!='running':continue
                    folder=Path(item['campaign'] if lane=='collection' else item['training_run'])
                    child=children.get((i,lane));token='collect_dataset.py' if lane=='collection' else 'manage_parallel_pilots.py'
                    live=child.poll() is None if child else owned(item[lane+'_pid'],token,folder)
                    progress=read(folder/'status.json');item[lane+'_progress']=progress
                    if live:
                        if stopping or floor:(folder/'STOP_REQUESTED').touch(exist_ok=True)
                    else:
                        good=progress.get('state')=='completed'
                        item[lane+'_state']='completed' if good else 'interrupted'
                        item[lane+'_finished_unix_s']=time.time()
                        item[lane+'_returncode']=child.returncode if child else None
                        if not good:item[lane+'_error']=progress.get('error',progress.get('reason','Child ended before completed status'))
                        children.pop((i,lane),None)
            for item in s['items']:
                if item['collection_state']=='completed' and item['training_state']=='waiting_for_data':
                    try:
                        data,audits=audit_dataset(Path(item['campaign']),item['clearance_mm'])
                        item['dataset']=str(data);item['audit']={k:{name:a[name] for name in ('available_positions','expected_positions','full_coverage','episodes','transitions','missing_grid_ids')} for k,a in audits.items()}
                        item['full_success_coverage']=all(a['full_coverage'] for a in audits.values());item['training_state']='ready'
                        save(out/f'audit_c{tag(item["clearance_mm"])}.json',audits)
                    except Exception as e:item.update(training_state='blocked_audit',audit_error=str(e))
            if not stopping and not floor:
                memory=free_vram();s['free_vram_mib']=memory
                for i,item in enumerate(s['items']):
                    if item['collection_state']!='queued':continue
                    device=s['parallel_collection_assignment'][f"{item['clearance_mm']:.2f}"];gpu=int(device[-1])
                    if memory[gpu]<12500:
                        item['waiting_reason']='Waiting for >=12500MiB free before new4-env simulator';continue
                    if source_hashes()!=s['sources'] or asset_hashes()!=s['assets']:
                        item.update(collection_state='blocked_source',collection_error='Frozen producer/assets changed');continue
                    command=[sys.executable,'-u',str(ROOT/'collect_dataset.py'),'--data_dir',item['campaign'],'--clearance_mm',str(item['clearance_mm']),'--device',device,'--num_envs','4','--initial_pose','grid_center','--compression',item['compression'],'--reserve_gb','30','--continue_after_pilot_failure']
                    child=spawn(command,out/f'collect_c{tag(item["clearance_mm"])}_parallel.log');children[(i,'collection')]=child
                    item.update(collection_state='running',collection_device=device,collection_pid=child.pid,collection_command=command,collection_started_unix_s=time.time());item.pop('waiting_reason',None)
                    memory[gpu]-=10000
                running=sum(x['training_state']=='running' for x in s['items'])
                for i,item in enumerate(s['items']):
                    if item['training_state']!='ready' or running>=4:continue
                    if memory[1]<8500:
                        item['training_waiting_reason']='Waiting for >=8500MiB free before adding ACT/DP pair';continue
                    folder=out/f'c{tag(item["clearance_mm"])}_seed0';folder.mkdir(exist_ok=False)
                    queue=dict(state='starting',pid=0,device='cuda:1',seed=0,epochs=100,mode='parallel',interface=s['interface'],jobs=[])
                    for alg in ('act','dp'):
                        command=[sys.executable,'-u',str(ROOT/'train_pose_policy.py'),'--config',str(ROOT/f'configs/{alg}_pose_v3.json'),'--data_dirs',item['dataset'],'--output_dir',str(folder/alg),'--clearance_mm',str(item['clearance_mm']),'--device','cuda:1','--seed','0','--epochs','100']
                        if not item['full_success_coverage']:command.append('--allow_partial')
                        queue['jobs'].append(dict(algorithm=alg,state='queued',command=command))
                    save(folder/'status.json',queue);save(folder/'dataset_audit.json',item['audit'])
                    child=spawn([sys.executable,'-u',str(ROOT/'tools/manage_parallel_pilots.py'),'--queue_dir',str(folder)],out/f'train_c{tag(item["clearance_mm"])}_parallel.log');children[(i,'training')]=child
                    item.update(training_state='running',training_run=str(folder),training_pid=child.pid,training_started_unix_s=time.time());item.pop('training_waiting_reason',None)
                    memory[1]-=5500;running+=1
            write()
            active=bool(s['active_collections'] or s['active_trainings'])
            if stopping or floor:
                if not active:s['state']='stopped_low_disk' if floor else 'stopped';break
            else:
                pending=any(x['collection_state'] in ('queued','running') or x['training_state'] in ('ready','running') or (x['training_state']=='waiting_for_data' and x['collection_state'] in ('queued','running')) for x in s['items'])
                if not pending:
                    s['state']='completed' if all(x['collection_state']==x['training_state']=='completed' for x in s['items']) else 'completed_with_issues';break
            time.sleep(10)
    except BaseException as e:
        s.update(state='error',error=str(e),traceback=traceback.format_exc());write();raise
    write()
if __name__=='__main__':main()
