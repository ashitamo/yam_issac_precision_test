"""Summarize completed autonomous evaluations; optionally refresh while they arrive."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def summarize(root):
    grouped = defaultdict(list)
    for line in (root/'episodes.jsonl').read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        grouped[row['seed'], row['step'], row['mode']].append(row)
    fig, (rates, drift) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    summary = []
    for seed in (42,43,44):
        points = []
        for (s,step,mode), rows in sorted(grouped.items()):
            if s != seed or mode != 'policy':
                continue
            n = len(rows)
            successes = sum(r['success'] for r in rows)
            deltas = [np.linalg.norm(r['trace'][-1]['after'][:2])-np.linalg.norm(r['initial'][:2]) for r in rows]
            by_side = []
            for sign in (-1,1):
                values = [np.mean([t['action'][0] for t in r['trace']]) for r in rows if np.sign(r['initial'][0])==sign]
                by_side.append(float(np.mean(values)) if values else None)
            pairs = []
            for f in grouped.get((s,step,'flip_x'), []):
                r = next(r for r in rows if r['start']==f['start'])
                mismatch = np.linalg.norm(np.asarray(f['initial'])-r['initial'])
                delta = lambda t: np.linalg.norm(t['trace'][0]['after'][:2])-np.linalg.norm(t['initial'][:2])
                pairs.append(dict(start=r['start'],initial_mismatch_mm=1000*mismatch,
                                  q_policy_minus_flip=np.subtract(*r['first_q']).tolist(),
                                  xy_policy_minus_flip_mm=1000*(delta(r)-delta(f)),
                                  success_policy=r['success'],success_flip=f['success']))
            holdout = grouped.get((s,step,'holdout'), [])
            summary.append(dict(seed=s,step=step,trials=n,success=successes,
                                early_xy_change_mm=1000*np.mean(deltas),mean_x_by_tip_side=by_side,
                                paired=pairs, holdout_success=sum(r['success'] for r in holdout),holdout_trials=len(holdout)))
            if n==10:
                points.append((step,successes/10,*by_side))
        if points:
            x,y,left,right = zip(*points)
            rates.plot(x,y,'.-',label=f'seed {seed}')
            drift.plot(x,left,'.--',label=f'{seed}: tip X < 0')
            drift.plot(x,right,'.-',label=f'{seed}: tip X > 0')
    rates.set(ylabel='Autonomous success (10 starts)',ylim=(-.03,1.03))
    drift.set(xlabel='Learner updates',ylabel='Mean X action, first 15 steps',ylim=(-1.05,1.05))
    for ax in (rates,drift):
        ax.grid(alpha=.25)
        if ax.lines:
            ax.legend()
    fig.tight_layout()
    fig.savefig(root/'progress.png')
    plt.close(fig)
    tmp=root/'summary.tmp'
    tmp.write_text(json.dumps(summary,indent=2))
    tmp.replace(root/'summary.json')
    return sum(r['trials']==10 for r in summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    seen=-1
    while True:
        report=args.output/'episodes.jsonl'
        if report.exists() and report.stat().st_size!=seen:
            seen=report.stat().st_size
            count=summarize(args.output)
            if count==198 and sum(1 for line in report.read_text().splitlines() if 'flip_x' in line and '100000' in line and json.loads(line)['seed']==44 and json.loads(line)['step']==100000)==10:
                break
        if not args.watch or (args.output/'evaluation_complete').exists():
            break
        time.sleep(15)
