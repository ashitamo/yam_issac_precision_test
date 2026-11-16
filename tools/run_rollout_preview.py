"""Evaluate two fixed Train/Val positions per latest queued checkpoint."""
import json,subprocess,sys,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from grid_splits import load_manifest

def save(path,data):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2)+'\n');t.replace(path)

def main():
 out=ROOT/'outputs/rollout_preview_20261113_001';out.mkdir(exist_ok=False)
 split=load_manifest();ids=[split['groups']['rollout_train'][0],split['groups']['rollout_val'][0]]
 q={'state':'running','pid':os.getpid(),'device':'cuda:0','scope':'diagnostic_2_positions_per_model','grid_ids':ids,'jobs':[]}
 for alg in ('act','dp'):
  requests=ROOT/f'outputs/policy_pilot_c0p50_seed0_20261113_001/{alg}/rollout_requests'
  request=max(requests.glob('epoch_*.json'));r=json.loads(request.read_text())
  q['jobs'].append({'algorithm':alg,'state':'queued','request':str(request),'checkpoint':r['checkpoint'],'output_dir':str(out/alg)})
 save(out/'status.json',q)
 for job in q['jobs']:
  if (out/'STOP_REQUESTED').exists():q['state']='stopped';break
  command=[sys.executable,'-u',str(ROOT/'evaluate_policy.py'),'--headless','--device','cuda:0','--checkpoint',job['checkpoint'],'--output_dir',job['output_dir'],'--grid_ids',*ids,'--kit_args=--/renderer/multiGpu/enabled=false']
  with (out/(job['algorithm']+'.log')).open('x') as log:
   child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   job.update(state='running',pid=child.pid,started_unix_s=time.time());save(out/'status.json',q)
   while child.poll() is None:
    if (out/'STOP_REQUESTED').exists():
     p=Path(job['output_dir']);p.mkdir(exist_ok=True);(p/'STOP_REQUESTED').touch()
    time.sleep(3)
   job.update(state='completed' if child.returncode==0 else 'failed',returncode=child.returncode,finished_unix_s=time.time());save(out/'status.json',q)
 else:q['state']='completed' if all(j['state']=='completed' for j in q['jobs']) else 'completed_with_errors'
 save(out/'status.json',q)
if __name__=='__main__':main()
