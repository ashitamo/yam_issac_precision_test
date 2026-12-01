"""Run four single-clearance DP experiments on two GPU lanes."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.run_policy_rollouts import read,save
from training_image_cache import build_episode,SCHEMA

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('device')
    parser.add_argument('clearances',type=float,nargs='+')
    args=parser.parse_args()
    base=ROOT/'outputs/grid9_300_20261121'
    python=str(ROOT/'tools/python_lab21.sh')
    def start(command,log):
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a') as stream:
            return subprocess.Popen([python,'-u',*command],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    for clearance in args.clearances:
        tag=f'c{clearance:.2f}'.replace('.','p')
        out=base/tag
        out.mkdir(parents=True,exist_ok=True)
        dataset=ROOT/'data/direct_grid_c0p50_c1p00_20261118'/('dataset_'+tag)
        if clearance<.5:
            campaign=ROOT/f'data/direct_grid300_repaired_{tag}_20261126'
            if read(campaign/'status.json').get('state')!='completed':
                name = 'record_centered.py' if clearance == .25 else 'record_centered_depth.py'
                recorder = Path('tools/expert_repair') / name
                if (campaign/'campaign.json').exists():
                    sources = read(campaign/'campaign.json')['sources']
                    legacy = Path('temp/expert_repair_20261125') / name
                    if str(legacy) in sources:
                        recorder = legacy
                cmd=['tools/collect_direct_grid_campaign.py','--data_dir',str(campaign),'--device',args.device,'--clearances',str(clearance),'--recorder',str(recorder)]
                if (campaign/'campaign.json').exists():cmd.append('--resume')
                child=start(cmd,out/'collection.log')
                if child.wait():raise RuntimeError('Collection failed: '+tag)
            dataset=campaign/('dataset_'+tag)
        cases=read(dataset/'manifest.json')['cases']
        assert all(c['status']=='success' for c in cases)
        config=read(ROOT/'outputs/direct_grid9_20261120/config.json')
        config['training'].update(epochs=300,batch_size=8,fixed_validation_samples=None,
            full_validation_every_epochs=15,evaluation_every_epochs=15,rollout_enabled=False,
            wandb_project=f'{tag}_DP_seed0_20261121',wandb_group='grid9_300_fullval',
            wandb_run_name='seed0_train_grid9_300')
        config['training'].pop('validation_budget',None)
        cache=ROOT/f'data/training_cache/{tag}_grid300_20261121'
        if clearance>=.5:
            cache=ROOT/f'data/training_cache/{tag}_direct_grid150_rgb320x180_20261118'
        elif not (cache/'manifest.json').exists():
            cache.mkdir(parents=True,exist_ok=True)
            entries={}
            for case in cases:
                row=build_episode((dataset/case['file']).resolve(),cache)
                entries[row['source']]=row
            save(cache/'manifest.json',dict(schema=SCHEMA,state='completed',episodes=entries,image_wh=[320,180],dtype='float32'))
        config['training']['image_cache_dir']=str(cache)
        save(out/'config.json',config)
        save(out/'split.json',read(ROOT/'outputs/direct_grid9_20261120/split.json'))
        cmd=['train_state_policy.py','--config',str(out/'config.json'),'--data_dirs',str(dataset),
             '--clearance_mm',str(clearance),'--device',args.device,'--output_dir',str(out/'train'),'--split_manifest',str(out/'split.json')]
        if (out/'train/checkpoints/latest.pt').exists():cmd.append('--resume')
        train=start(cmd,out/'train.log')
        while not (out/'train/metrics.jsonl').exists():
            if train.poll() is not None:raise RuntimeError('Trainer initialization failed')
            time.sleep(3)
        start(['tools/wandb_metrics.py','--watch','--mode','online','--run_dirs',str(out/'train')],out/'wandb.log')
        evaluator=start(['tools/evaluate_grid9_val81.py',str(out),args.device],out/'rollout.log')
        publisher=start(['tools/publish_grid9_300.py',str(out)],out/'publish.log')
        save(out/'jobs.json',dict(train=train.pid,rollout=evaluator.pid,publish=publisher.pid,device=args.device))
        if train.wait():raise RuntimeError('Training failed '+tag)
        if evaluator.wait():raise RuntimeError('Evaluation failed '+tag)
        if publisher.wait():raise RuntimeError('Publication failed '+tag)

if __name__=='__main__':main()
