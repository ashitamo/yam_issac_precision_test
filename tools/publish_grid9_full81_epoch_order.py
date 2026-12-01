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
while read(out/'status.json').get('state') != 'completed':
    time.sleep(20)
cursor = out/'wandb_epoch_order_status.json'
published = set(read(cursor).get('published', []))
run = wandb.init(project=options['wandb_project'], group=options['wandb_group'],
                 id=options['wandb_project'][:5]+'-grid9-full81-epochs', resume='allow',
                 name='seed0_grid9_full81_epoch_order', dir=str(ROOT/'outputs/wandb'))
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
            values = public_metrics(dict(row, epoch=int(path.parent.name.split('_')[1])))
            for clip in row['videos']:
                file = out/clip
                grid = file.stem.removesuffix('_overview_wrist')
                group = 'seen' if grid in groups['train'] else 'unseen'
                values[f'video/{group}/{grid}'] = wandb.Video(str(file), format='mp4')
            run.log(values, step=values["checkpoint_epoch"])
            published.add(path.parent.name)
            save(cursor, dict(url=run.url, published=sorted(published)))
        if len(published) == 20:
            break
        time.sleep(20)
