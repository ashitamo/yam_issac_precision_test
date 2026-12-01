"""Publish completed full-grid checkpoint results and their nine clips."""
import json
from pathlib import Path
import sys
import time

from wandb_rollouts import ROOT, public_metrics, wandb
from run_policy_rollouts import read, save

source = Path(sys.argv[1]).resolve()
out = source / 'all_checkpoints_rollout81'
options = read(source/'config.json')['training']
groups = read(source/'split.json')['groups']
cursor = out/'wandb_status.json'
published = set(read(cursor).get('published', []))
run = wandb.init(project=options['wandb_project'], group=options['wandb_group'],
                 id=options['wandb_project'][:5]+'-grid300-full81', resume='allow',
                 name='seed0_grid9_300_full81', dir=str(ROOT/'outputs/wandb'))
run.define_metric('checkpoint_epoch', hidden=True)
run.define_metric('*', step_metric='checkpoint_epoch')
with run:
    while True:
        for path in sorted(out.glob('epoch_*/summary.json')):
            if path.parent.name in published:
                continue
            row = read(path)
            if row.get('state') != 'completed':
                continue
            events=[json.loads(x) for x in (source/'train/metrics.jsonl').read_text().splitlines()]
            epoch=int(path.parent.name.split('_')[1])
            values = public_metrics(dict(row, epoch=int(path.parent.name.split('_')[1])))
            for kind,prefix in [('epoch_train','train'),('val','val')]:
                matches=[x for x in events if x['kind']==kind and x['epoch']==epoch]
                if matches:
                    for key in ('loss','action_loss'):
                        if key in matches[-1]:values[f'{prefix}/{key}']=matches[-1][key]
            action=[x['action_loss'] for x in events if x['kind']=='train' and x['epoch']==epoch and 'action_loss' in x]
            if action:values['train/action_loss']=sum(action)/len(action)
            for clip in row['videos']:
                file = out/clip
                grid = file.stem.removesuffix('_overview_wrist')
                group = 'seen' if grid in groups['train'] else 'unseen'
                values[f'video/{group}/{grid}'] = wandb.Video(str(file), format='mp4')
            run.log(values)
            published.add(path.parent.name)
            save(cursor, dict(url=run.url, published=sorted(published)))
        if len(published) == 20:
            break
        time.sleep(20)
