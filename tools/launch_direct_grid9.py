"""Train a sparse checkerboard model and evaluate its final checkpoint."""
import argparse
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grid_splits import load_manifest, validate_manifest
from tools.run_policy_rollouts import aggregate, read, save, worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clearance', type=float, choices=(0.5, 1.0), default=1.0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    options = parser.parse_args()
    tag = f'c{options.clearance:.2f}'.replace('.', 'p')
    output = ROOT / 'outputs/direct_grid9_20261120'
    if options.clearance == 0.5:
        output = output / tag
    output.mkdir(parents=True, exist_ok=True)
    train = output / 'train'
    if train.exists() and not options.resume:
        raise FileExistsError(train)
    split = load_manifest()
    split['points'] = [p for p in split['points'] if p['row'] % 2 == p['col'] % 2 == 0]
    for p in split['points']:
        p['split'] = 'train' if (p['row']//2 + p['col']//2) % 2 == 0 else 'val'
    groups = {g: [p['grid_id'] for p in split['points'] if p['split'] == g] for g in ('train', 'val')}
    split.update(side_count=9, spacing_m=2*split['spacing_m'],
                 rule='(row // 2 + col // 2) % 2 == 0 => train',
                 rollout_selection={'method': 'first 16 per group in row-major order'},
                 groups=dict(**groups, final_all=[p['grid_id'] for p in split['points']],
                             rollout_train=groups['train'][:16], rollout_val=groups['val'][:16]))
    manifest = output / 'split.json'
    save(manifest, validate_manifest(split))
    config = read(ROOT / f'outputs/direct_grid150_20261118/{tag}/config.json')
    config['training'].update(epochs=150, batch_size=8, rollout_enabled=False,
                              wandb_project=f'{tag}_DP_seed0_20261120',
                              wandb_group='direct_grid9_b8', wandb_run_name='seed0_train_grid9')
    config['experiment'].update(split='9x9 checkerboard Train41 Val40', rollout_timeout_s=12)
    cfg = output / 'config.json'
    for key in ('rollout_grid_ids', 'rollout_video_grid_ids'):
        config['training'].pop(key, None)
    if options.resume:
        config = read(cfg)
    else:
        save(cfg, config)
    python = str(ROOT / 'tools/python_lab21.sh')
    subprocess.run([python, '-u', 'train_state_policy.py', '--config', str(cfg),
                    '--data_dirs', f'data/direct_grid_c0p50_c1p00_20261118/dataset_{tag}',
                    '--clearance_mm', str(options.clearance), '--device', options.device, '--output_dir', str(train),
                    '--split_manifest', str(manifest), *(['--resume'] if options.resume else [])], cwd=ROOT, check=True)
    if read(train/'status.json').get('state') != 'completed':
        raise RuntimeError('Training did not complete')
    checkpoint = train/'checkpoints/latest.pt'
    args = SimpleNamespace(device=options.device, episode_seconds=12, scope='grid9_final81',
                           execution_horizon=8, record_video=False, runtime_profile='fast_cpu16',
                           worker_timeout=2400, start_mode='grasped_center')
    ids = split['groups']['final_all']
    rows = []
    out = output/'rollout'
    for start in range(0, len(ids), 32):
        batch = worker(checkpoint, out/f'batch_{start//32:03d}', ids[start:start+32],
                       args, output/'STOP_REQUESTED')
        for row in batch:
            row['group'] = 'train' if row['grid_id'] in groups['train'] else 'val'
        rows.extend(batch)
        save(out/'progress.json', dict(completed=len(rows), total=len(ids)))
    save(out/'summary.json', dict(state='completed', timeout_s=12, summary=aggregate(rows, ids), rows=rows))


if __name__ == '__main__':
    main()
