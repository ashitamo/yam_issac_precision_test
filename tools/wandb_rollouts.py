"""Publish completed rollout curves for one explicitly selected training run."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,'/workspace/yam_wandb_runtime')
import wandb

def public_metrics(row):
    """Public W&B groups; counts needed for integrity remain in JSON/config."""
    values={'checkpoint_epoch':row['epoch']}
    if 'optimizer_step' in row:values['optimizer_step']=row['optimizer_step']
    summary=row['summary']
    groups={'all':summary['all'], 'seen':summary.get('train',summary.get('seen',{})),
            'unseen':summary.get('val',summary.get('unseen',{}))}
    for group,metrics in groups.items():
        if metrics.get('total')==0:continue
        for key,value in metrics.items():
            if key not in ('completed','total','strict_evaluated','strict_successes','task_success_rate') and isinstance(value,(int,float,bool)):
                public_key='successes' if key=='task_successes' else key
                values[f'{group}/{public_key}']=value
        if 'success_rate' not in metrics and isinstance(metrics.get('task_success_rate'),(int,float)):
            values[f'{group}/success_rate']=metrics['task_success_rate']
    if 'evaluation_wall_seconds' in row:values['charts/evaluation_seconds']=row['evaluation_wall_seconds']
    return values

def video_key(path):
    grid=Path(path).stem.removesuffix('_overview_wrist')
    from grid_splits import load_manifest
    groups=load_manifest()['groups']
    if grid in groups['train']:group='seen'
    elif grid in groups['val']:group='unseen'
    else:raise ValueError('Unknown video grid: '+grid)
    return f'video/{group}/{grid}'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--mode',choices=['online','offline'],default='online');a=p.parse_args()
    directory=a.run_dir.resolve();relative=str(directory.relative_to(ROOT));events=directory/'rollout_metrics.jsonl'
    rows=[json.loads(x) for x in events.read_text().splitlines()]
    identity=hashlib.sha256(('rollout:'+relative).encode()).hexdigest()[:12]
    state=ROOT/'outputs/wandb/bridges'/f'{identity}_rollout.json';state.parent.mkdir(parents=True,exist_ok=True)
    previous=json.loads(state.read_text()) if state.exists() else {};cursor=previous.get('events',0)
    if len(rows)<=cursor:return
    config_path=directory/'config.json'
    options=json.loads(config_path.read_text()).get('training',{}) if config_path.exists() else {}
    run=wandb.init(project=options.get('wandb_project','yam-pick-insert'),id=identity,resume='allow' if a.mode=='online' else None,
        mode=a.mode,dir=str(ROOT/'outputs/wandb'),name=options.get('wandb_rollout_run_name',directory.name+'-rollout-'+directory.parent.name),
        group=options.get('wandb_group',directory.parent.name),job_type='policy-rollout',config={'training_run':relative,'evaluation_device':rows[-1].get('evaluation_device'),'positions':rows[-1]['summary']['all']['total'],'train':rows[-1]['summary']['train']['total'],'val':rows[-1]['summary']['val']['total'],'seen_includes_center':True,'success_definition':rows[-1].get('success_definition','legacy_release_settle_v1')})
    run.define_metric('checkpoint_epoch',hidden=True)
    if all('optimizer_step' in row for row in rows):
        run.define_metric('optimizer_step',hidden=True);run.define_metric('*',step_metric='optimizer_step')
    else:run.define_metric('*',step_metric='checkpoint_epoch')
    try:
        for row in rows[cursor:]:
            values=public_metrics(row)
            for video in row.get('videos',[]):
                path=Path(video)
                if not path.is_file():raise FileNotFoundError(path)
                values[video_key(path)]=wandb.Video(str(path),format='mp4')
            run.log(values)
        run.summary['training_run']=relative
        if 'optimizer_step' in rows[-1]:run.summary['latest_optimizer_step']=rows[-1]['optimizer_step']
        else:run.summary['latest_checkpoint_epoch']=rows[-1]['epoch']
        run.finish()
        temp=state.with_suffix('.tmp');temp.write_text(json.dumps({'events':len(rows),'url':run.url,'mode':a.mode},indent=2));temp.replace(state)
    except BaseException:run.finish(exit_code=1);raise
if __name__=='__main__':main()
