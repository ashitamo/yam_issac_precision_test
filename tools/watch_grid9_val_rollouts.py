"""Evaluate a fixed nine-point grid whenever a grid9 validation checkpoint exists."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grid_splits import load_manifest
from tools.run_policy_rollouts import aggregate, read, save, worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('device')
    options = parser.parse_args()
    source = options.output.resolve()
    train = source / 'train'
    out = source / 'val_rollout9'
    groups = load_manifest(source / 'split.json')['groups']
    seen = ['r00_c00', 'r00_c16', 'r16_c00', 'r16_c16', 'r08_c08']
    unseen = ['r02_c04', 'r04_c14', 'r12_c02', 'r14_c12']
    assert set(seen) <= set(groups['train']) and set(unseen) <= set(groups['val'])
    ids = seen + unseen
    config = read(source / 'config.json')
    config['training']['wandb_rollout_run_name'] = 'seed0_grid9_val_rollout9'
    save(out / 'config.json', config)
    args = SimpleNamespace(device=options.device, episode_seconds=12, scope='grid9_val_rollout9',
                           execution_horizon=8, record_video=False, runtime_profile='fast_cpu16',
                           worker_timeout=2400, start_mode='grasped_center')
    while True:
        events = [json.loads(line) for line in (train/'metrics.jsonl').read_text().splitlines(keepends=True)
                  if line.endswith('\n')]
        validations = {e['epoch']: e for e in events if e['kind'] in ('val_subset', 'val_full')}
        results = []
        for epoch, val in sorted(validations.items()):
            checkpoint = train/f'checkpoints/epoch_{epoch:03d}.pt'
            if not checkpoint.exists():
                continue
            folder = out/checkpoint.stem
            summary = folder/'summary.json'
            if not summary.exists():
                folder.mkdir(parents=True, exist_ok=True)
                for attempt in range(2):
                    try:
                        with (out/'gpu.lock').open('a') as lock:
                            fcntl.flock(lock, fcntl.LOCK_EX)
                            rows = worker(checkpoint, folder/f'attempt_{time.time_ns()}', ids, args,
                                          out/'STOP_REQUESTED')
                        break
                    except RuntimeError:
                        if attempt or (out/'STOP_REQUESTED').exists():
                            raise
                for row in rows:
                    row['group'] = 'train' if row['grid_id'] in seen else 'val'
                stats = aggregate(rows, ids)
                # Seen includes all five training points, including the center.
                save(summary, dict(epoch=epoch, optimizer_step=val['global_step'],
                                   evaluation_device=options.device, timeout_s=12,
                                   scope=args.scope, summary={k: stats[k] for k in ('all','train','val')},
                                   validation=val, rows=rows))
                print(f'Completed epoch {epoch} rollout', flush=True)
            results.append(read(summary))
            event_file = out/'rollout_metrics.jsonl'
            event_file.write_text(''.join(json.dumps({k:v for k,v in row.items() if k!='rows'})+'\n'
                                          for row in results))
            subprocess.run([str(ROOT/'tools/python_lab21.sh'), str(ROOT/'tools/wandb_rollouts.py'),
                            '--run_dir', str(out)], cwd=ROOT)
        if read(train/'status.json').get('state') == 'completed' and len(results) == len(validations):
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
