"""Run all 81 grid9 positions with video for every saved epoch."""
import argparse
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grid_splits import load_manifest
from tools.run_policy_rollouts import aggregate, read, save, sha, worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('device')
    options = parser.parse_args()
    source = options.source.resolve()
    out = source / 'all_checkpoints_rollout81'
    groups = load_manifest(source / 'split.json')['groups']
    video_ids = ['r00_c00', 'r00_c16', 'r16_c00', 'r16_c16', 'r08_c08',
                 'r02_c04', 'r04_c14', 'r12_c02', 'r14_c12']
    ids = video_ids + [grid for grid in groups['final_all'] if grid not in video_ids]
    seen = set(groups['train'])
    while read(source/'train/status.json').get('state') != 'completed':
        available = {int(p.stem.split('_')[1]) for p in (source/'train/checkpoints').glob('epoch_*.pt')}
        pending = sorted(e for e in available if e % 15 == 0 and not (out/f'epoch_{e:03d}/summary.json').exists())
        if pending:
            break
        time.sleep(15)
    checkpoints = sorted(p for p in (source/'train/checkpoints').glob('epoch_*.pt') if int(p.stem.split('_')[1]) % 15 == 0)
    if not checkpoints:
        raise FileNotFoundError('No epoch checkpoints')
    args = SimpleNamespace(device=options.device, episode_seconds=12, scope='grid9_full81_video',
                           execution_horizon=8, record_video=True, video_grid_ids=video_ids, runtime_profile='fast_cpu16',
                           worker_timeout=2400, start_mode='grasped_center')
    for index, checkpoint in enumerate(checkpoints):
        folder = out / checkpoint.stem
        fingerprint = sha(checkpoint)
        if read(folder/'summary.json').get('checkpoint_sha256') == fingerprint:
            continue
        rows, videos = [], []
        for start in range(0, len(ids), 16):
            positions = ids[start:start+16]
            expected_videos = len(set(positions) & set(video_ids))
            batch = folder / f'batch_{start//16:02d}'
            for attempt in sorted(batch.glob('attempt_*')):
                status = read(attempt/'status.json')
                clips = sorted((attempt/'videos').glob('*.mp4'))
                if (status.get('state') == 'completed' and status.get('checkpoint_sha256') == fingerprint
                        and status.get('grid_ids') == positions and len(clips) == expected_videos):
                    batch_rows = status['rows']
                    break
            else:
                attempt = batch / f'attempt_{time.time_ns()}'
                batch_rows = worker(checkpoint, attempt, positions, args, out/'STOP_REQUESTED')
                clips = sorted((attempt/'videos').glob('*.mp4'))
                if len(clips) != expected_videos:
                    raise RuntimeError(f'Missing videos in {attempt}: {len(clips)}/{expected_videos}')
            for row in batch_rows:
                row['group'] = 'train' if row['grid_id'] in seen else 'val'
            rows.extend(batch_rows)
            videos.extend(str(p.relative_to(out)) for p in clips)
            save(out/'status.json', dict(state='running', checkpoint=checkpoint.stem,
                                        checkpoints_completed=index, checkpoints_total=len(checkpoints),
                                        positions_completed=len(rows), positions_total=len(ids)))
        save(folder/'summary.json', dict(state='completed', checkpoint_sha256=fingerprint,
                                         timeout_s=12, summary=aggregate(rows, ids), rows=rows, videos=videos))
    if read(source/'train/status.json').get('state') != 'completed' or len(checkpoints)<20:
        time.sleep(15)
        main()
        return
    save(out/'status.json', dict(state='completed', checkpoints_completed=20, checkpoints_total=20))


if __name__ == '__main__':
    main()
