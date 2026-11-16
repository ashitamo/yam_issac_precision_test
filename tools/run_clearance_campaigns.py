"""Durable dual-GPU collection/training pipeline, one dataset per clearance."""
import argparse,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from collect_dataset import source_hashes,asset_hashes
from dataset_v2 import AbsoluteTcpDataset

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def alive(pid):
    if not pid:return False
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except OSError:return False

def tag(value):return f'{value:.2f}'.replace('.','p')

def audit_dataset(campaign,clearance):
    data=campaign/f'dataset_c{tag(clearance)}';audits={}
    for split in ('train','val'):
        ds=AbsoluteTcpDataset([data],split=split,clearance_mm=clearance,require_full_coverage=False)
        audits[split]=ds.audit
    return data,audits

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output_dir',type=Path,required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    out=args.output_dir.resolve();status_path=out/'status.json';children={}
    if args.resume:
        state=read(status_path)
        if not state:raise RuntimeError('Missing pipeline state')
        if alive(state.get('pid')):raise RuntimeError('Pipeline owner still alive')
        state.update(pid=os.getpid(),state='running',error=None)
    else:
        out.mkdir(parents=True,exist_ok=False)
        items=[]
        for clearance in (.5,1.,.25,.1):
            campaign=ROOT/f'data/c{tag(clearance)}_warning_center_checkerboard_20261113_001'
            if clearance!=.5 and campaign.exists():raise RuntimeError('Choose fresh campaign path: '+str(campaign))
            items.append(dict(clearance_mm=clearance,campaign=str(campaign),collection_state='completed' if clearance==.5 else 'queued',training_state='waiting_for_data',compression='lzf' if clearance==.5 else 'gzip'))
        state=dict(state='running',pid=os.getpid(),started_unix_s=time.time(),items=items,
            active_collection=None,active_training=None,sources=source_hashes(),assets=asset_hashes(),
            training_seed=0,epochs=100,interface='pose10_rotation6d_rgb320x180_obs2_v3',
            disk_reserve_gb=30,collection_order=[1.,.25,.1],gpu_collection='cuda:0',gpu_training='cuda:1',
            compression_reason='Use lossless gzip level1 for remaining clearances to leave room for all data and checkpoints')
    save(status_path,state)
    def spawn(command,log):
        with log.open('x') as stream:
            return subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    def write():
        state['updated_unix_s']=time.time();state['free_disk_gb']=shutil.disk_usage(ROOT).free/1e9
        save(status_path,state)
    try:
        while True:
            stopping=(out/'STOP_REQUESTED').exists()
            free=shutil.disk_usage(ROOT).free/1e9
            disk_floor=free<30
            state['disk_floor_reached']=disk_floor
            for lane in ('collection','training'):
                active=state.get('active_'+lane)
                if active is None:continue
                item=state['items'][active];child=children.get(lane);pid=item[lane+'_pid']
                live=child.poll() is None if child else alive(pid)
                folder=Path(item['campaign'] if lane=='collection' else item['training_run'])
                if child is None and live:
                    command=Path(f'/proc/{pid}/cmdline').read_bytes()
                    expected=b'collect_dataset.py' if lane=='collection' else b'manage_parallel_pilots.py'
                    if expected not in command or str(folder).encode() not in command:
                        live=False  # PID reuse: never signal or adopt an unrelated process.

                progress=read(folder/'status.json');item[lane+'_progress']=progress
                if live:
                    if stopping or disk_floor:(folder/'STOP_REQUESTED').touch(exist_ok=True)
                else:
                    good=progress.get('state')=='completed'
                    item[lane+'_state']='completed' if good else 'interrupted'
                    item[lane+'_finished_unix_s']=time.time()
                    item[lane+'_returncode']=child.returncode if child else None
                    if not good:item[lane+'_error']=progress.get('error',progress.get('reason','Child ended without completed status'))
                    state['active_'+lane]=None;children.pop(lane,None)
            # Audit completed datasets once. Failed demonstrations remain excluded, never relabeled.
            for item in state['items']:
                if item['collection_state']=='completed' and item['training_state']=='waiting_for_data':
                    try:
                        data,audits=audit_dataset(Path(item['campaign']),item['clearance_mm'])
                        item['dataset']=str(data);item['audit']={s:{k:a[k] for k in ('available_positions','expected_positions','full_coverage','episodes','transitions','missing_grid_ids')} for s,a in audits.items()}
                        item['full_success_coverage']=all(a['full_coverage'] for a in audits.values())
                        item['training_state']='ready'
                        save(out/f'audit_c{tag(item["clearance_mm"])}.json',audits)
                    except Exception as e:
                        item.update(training_state='blocked_audit',audit_error=str(e))
            if not stopping and not disk_floor:
                if state['active_collection'] is None:
                    pending=next((i for i,x in enumerate(state['items']) if x['collection_state']=='queued'),None)
                    if pending is not None:
                        item=state['items'][pending]
                        if source_hashes()!=state['sources'] or asset_hashes()!=state['assets']:
                            item.update(collection_state='blocked_source',collection_error='Frozen producer/assets changed')
                        else:
                            command=[sys.executable,'-u',str(ROOT/'collect_dataset.py'),'--data_dir',item['campaign'],'--clearance_mm',str(item['clearance_mm']),'--device','cuda:0','--num_envs','4','--initial_pose','grid_center','--compression',item['compression'],'--reserve_gb','30','--continue_after_pilot_failure']
                            child=spawn(command,out/f'collect_c{tag(item["clearance_mm"])}.log');children['collection']=child
                            item.update(collection_state='running',collection_pid=child.pid,collection_command=command,collection_started_unix_s=time.time());state['active_collection']=pending
                if state['active_training'] is None:
                    ready=next((i for i,x in enumerate(state['items']) if x['training_state']=='ready'),None)
                    if ready is not None:
                        item=state['items'][ready];folder=out/f'c{tag(item["clearance_mm"])}_seed0';folder.mkdir(exist_ok=False)
                        queue=dict(state='starting',pid=0,device='cuda:1',seed=0,epochs=100,interface=state['interface'],mode='parallel',jobs=[])
                        for alg in ('act','dp'):
                            command=[sys.executable,'-u',str(ROOT/'train_pose_policy.py'),'--config',str(ROOT/f'configs/{alg}_pose_v3.json'),'--data_dirs',item['dataset'],'--output_dir',str(folder/alg),'--clearance_mm',str(item['clearance_mm']),'--device','cuda:1','--seed','0','--epochs','100']
                            if not item['full_success_coverage']:command.append('--allow_partial')
                            queue['jobs'].append(dict(algorithm=alg,state='queued',command=command))
                        save(folder/'status.json',queue);save(folder/'dataset_audit.json',item['audit'])
                        child=spawn([sys.executable,'-u',str(ROOT/'tools/manage_parallel_pilots.py'),'--queue_dir',str(folder)],out/f'train_c{tag(item["clearance_mm"])}.log');children['training']=child
                        item.update(training_state='running',training_run=str(folder),training_pid=child.pid,training_started_unix_s=time.time());state['active_training']=ready
            write()
            if stopping or disk_floor:
                if state['active_collection'] is None and state['active_training'] is None:
                    state['state']='stopped_low_disk' if disk_floor else 'stopped';break
            else:
                collect_pending=any(x['collection_state'] in ('queued','running') for x in state['items'])
                train_pending=any(x['training_state'] in ('ready','running') or (x['training_state']=='waiting_for_data' and x['collection_state'] in ('queued','running')) for x in state['items'])
                if not collect_pending and not train_pending:
                    state['state']='completed' if all(x['collection_state']==x['training_state']=='completed' for x in state['items']) else 'completed_with_issues';break
            time.sleep(10)
    except BaseException as error:
        state.update(state='error',error=str(error),traceback=traceback.format_exc());write();raise
    write()
if __name__=='__main__':main()
