"""Background queue for full-size ACT/DP pilots on one dedicated GPU."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dataset_v2 import AbsoluteTcpDataset

def save(path,value):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(path)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--campaign',type=Path,required=True);args=p.parse_args()
 out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
 campaign=args.campaign.resolve();state=json.loads((campaign/'collection.json').read_text());folder=campaign/'dataset_c0p50'
 workers=sorted({(folder/c['file']).resolve().parents[1] for c in state['cases'].values() if c['status'] in ('success','task_failure')})
 snapshot={'cases':state['cases'],'data_dirs':[str(x) for x in workers],'campaign':str(campaign),'created_unix_s':time.time()}
 audits={}
 for split in ('train','val'):
  ds=AbsoluteTcpDataset(workers,split=split,clearance_mm=.5,require_full_coverage=False);audits[split]=ds.audit
 assert audits['train']['available_positions']==15 and audits['val']['available_positions']==16
 save(out/'data_snapshot.json',snapshot);save(out/'data_audit.json',audits)
 queue={'state':'running','pid':os.getpid(),'device':'cuda:1','seed':0,'epochs':100,'run_kind':'partial_pilot','jobs':[]}
 for alg in ('act','dp'):
  command=[sys.executable,'-u',str(ROOT/'train_policy.py'),'--config',str(ROOT/f'configs/{alg}_v2.json'),'--data_dirs',*[str(x) for x in workers],'--output_dir',str(out/alg),'--clearance_mm','0.5','--device','cuda:1','--seed','0','--epochs','100','--allow_partial']
  queue['jobs'].append({'algorithm':alg,'state':'queued','command':command})
 save(out/'status.json',queue)
 for job in queue['jobs']:
  if (out/'STOP_REQUESTED').exists():queue['state']='stopped';break
  with (out/(job['algorithm']+'.log')).open('x') as log:
   child=subprocess.Popen(job['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   job.update(state='running',pid=child.pid,started_unix_s=time.time());save(out/'status.json',queue)
   while child.poll() is None:
    if (out/'STOP_REQUESTED').exists():
     target=out/job['algorithm'];target.mkdir(exist_ok=True);(target/'STOP_REQUESTED').touch()
    time.sleep(5)
   job.update(state='completed' if child.returncode==0 else 'failed',returncode=child.returncode,finished_unix_s=time.time());save(out/'status.json',queue)
 else:queue['state']='completed' if all(j['state']=='completed' for j in queue['jobs']) else 'completed_with_errors'
 save(out/'status.json',queue)
if __name__=='__main__':main()
