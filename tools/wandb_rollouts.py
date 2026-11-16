"""Publish completed rollout curves for one explicitly selected training run."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/workspace/yam_wandb_runtime')
import wandb

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--mode',choices=['online','offline'],default='online');a=p.parse_args()
    directory=a.run_dir.resolve();relative=str(directory.relative_to(ROOT));events=directory/'rollout_metrics.jsonl'
    rows=[json.loads(x) for x in events.read_text().splitlines()]
    identity=hashlib.sha256(('rollout:'+relative).encode()).hexdigest()[:12]
    state=ROOT/'outputs/wandb/bridges'/f'{identity}_rollout.json';state.parent.mkdir(parents=True,exist_ok=True)
    previous=json.loads(state.read_text()) if state.exists() else {};cursor=previous.get('events',0)
    if len(rows)<=cursor:return
    run=wandb.init(project='yam-pick-insert',id=identity,resume='allow' if a.mode=='online' else None,
        mode=a.mode,dir=str(ROOT/'outputs/wandb'),name=directory.name+'-rollout-'+directory.parent.name,
        group=directory.parent.name,job_type='policy-rollout',config={'training_run':relative,'positions':rows[-1]['summary']['all']['total'],'train':rows[-1]['summary']['train']['total'],'val':rows[-1]['summary']['val']['total']})
    run.define_metric('checkpoint_epoch');run.define_metric('*',step_metric='checkpoint_epoch')
    try:
        for row in rows[cursor:]:
            values={'checkpoint_epoch':row['epoch']}
            for group,metrics in row['summary'].items():
                for key,value in metrics.items():
                    if isinstance(value,(int,float,bool)):values[f'rollout/{group}/{key}']=value
            run.log(values)
        run.summary['training_run']=relative;run.summary['latest_checkpoint_epoch']=rows[-1]['epoch']
        run.finish()
        temp=state.with_suffix('.tmp');temp.write_text(json.dumps({'events':len(rows),'url':run.url,'mode':a.mode},indent=2));temp.replace(state)
    except BaseException:run.finish(exit_code=1);raise
if __name__=='__main__':main()
