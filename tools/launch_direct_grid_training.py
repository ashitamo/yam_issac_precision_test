"""Start each formal150-epoch DP run only after full selected coverage and cache readiness."""
import sys,json,time,subprocess,concurrent.futures,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.run_policy_rollouts import read,save
from training_image_cache import build_episode,load_cache,SCHEMA
from types import SimpleNamespace
CAMPAIGN=ROOT/'data/direct_grid_c0p50_c1p00_20261118'
OUT=ROOT/'outputs/direct_grid150_20261118'

def main():
 OUT.mkdir(parents=True,exist_ok=True);jobs={};started=time.time()
 for clearance in [.5,1.]:
  tag=f'c{clearance:.2f}'.replace('.','p');dataset=CAMPAIGN/('dataset_'+tag)
  while True:
   progress=read(CAMPAIGN/'status.json');cases=read(dataset/'manifest.json').get('cases',[])
   if len(cases)==289 and all(c.get('status')=='success' for c in cases):break
   if progress.get('state') in ('error','stopped'):raise RuntimeError('Collection is blocked: '+str(progress.get('error')))
   save(OUT/'launch_status.json',dict(state='waiting_collection',clearance_mm=clearance,jobs=jobs,collection=progress.get('clearances',{})));time.sleep(5)
  sources=[(dataset/c['file']).resolve() for c in cases];cache=ROOT/f'data/training_cache/{tag}_direct_grid150_rgb320x180_20261118';cache.mkdir(parents=True,exist_ok=True)
  save(OUT/'launch_status.json',dict(state='building_cache',clearance_mm=clearance,jobs=jobs))
  if not (cache/'manifest.json').exists():
   entries={}
   with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
    for row in pool.map(build_episode,sources,[cache]*len(sources)):
     entries[row['source']]=row;save(cache/'status.json',dict(state='building',completed=len(entries),total=289))
   save(cache/'manifest.json',dict(schema=SCHEMA,state='completed',selection=str(dataset/'manifest.json'),clearance_mm=clearance,image_wh=[320,180],dtype='float32',preprocessing='CPU bilinear lossless float32',episodes=entries))
  load_cache(cache,[SimpleNamespace(path=p) for p in sources]);save(cache/'status.json',dict(state='completed',completed=289,total=289))
  config=json.loads((ROOT/'configs/dp_state22_c0p50_b8.json').read_text());options=config['training'];options.update(epochs=150,batch_size=8,num_workers=2,log_every=100,seed=0,image_cache_dir=str(cache),warmup_steps=500,evaluation_every_epochs=15,fixed_validation_samples=512,rollout_enabled=True,rollout_device='cuda:1',rollout_runtime_profile='fast_cpu16',rollout_execution_horizon=8,rollout_start_mode='grasped_center',rollout_batch_envs=9,rollout_record_video=True,wandb_project=f'{tag}_DP_seed0_20261118',wandb_group='direct_grid150_b8',wandb_run_name='seed0_train_grid150',wandb_rollout_run_name='seed0_rollout_grid150')
  config['experiment']=dict(expert_profile='grasped_direct_v4',task='held peg,direct approach,insert10mm_s,release30mm',training_budget='150 actual shuffled epochs,not fixed updates',initialization='scratch except ImageNet ResNet18',split='fixed checkerboard Train145 Val144')
  cfg=OUT/tag/'config.json';save(cfg,config);train=OUT/tag/'train';cmd=[str(ROOT/'tools/python_lab21.sh'),'-u',str(ROOT/'train_state_policy.py'),'--config',str(cfg),'--data_dirs',str(dataset),'--clearance_mm',str(clearance),'--device','cuda:0','--output_dir',str(train)]
  if train.exists():raise RuntimeError('Refuse duplicate training output: '+str(train))
  with (cfg.parent/'train.log').open('w') as log:child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  jobs[tag]=dict(training_pid=child.pid,device='cuda:0',clearance_mm=clearance,train_dir=str(train),config=str(cfg));save(OUT/'jobs.json',jobs)
  # External observer starts after the trainer has created metrics and status.
  for _ in range(240):
   if (train/'metrics.jsonl').exists():break
   if child.poll() is not None:raise RuntimeError('Training failed to initialize;see '+str(cfg.parent/'train.log'))
   time.sleep(2)
  with (cfg.parent/'wandb.log').open('w') as log:
   observer=subprocess.Popen([str(ROOT/'tools/python_lab21.sh'),str(ROOT/'tools/wandb_metrics.py'),'--run_dirs',str(train),'--watch'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  jobs[tag]['wandb_pid']=observer.pid;save(OUT/'jobs.json',jobs);print('Started',tag,'150epochs,batch8,GPU0',flush=True)
 save(OUT/'launch_status.json',dict(state='both_trainings_launched',jobs=jobs,elapsed_s=time.time()-started))
if __name__=='__main__':main()
