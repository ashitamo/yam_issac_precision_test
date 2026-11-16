"""Precision batch validation with a fresh process as the reset boundary."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def summarize(collection, replay):
    """Keep original task labels separate from each replay condition."""
    if replay.get('command_mode')!='tcp' or replay.get('reset_mode')!='fresh':
        raise ValueError('This certification requires fresh-process TCP replay')
    originals = {e['env_id']:e for e in collection['episodes']}
    rows = replay.get('rows',[])
    count = collection['num_envs']
    if (len(originals)!=count or len(collection['episodes'])!=count or len(rows)!=count
            or {r['env_id'] for r in rows}!=set(range(count))):
        raise ValueError('Require one complete episode and replay row per environment')
    result = []
    for row in sorted(rows,key=lambda r:r['env_id']):
        original = originals[row['env_id']]
        if original['grid_id']!=row['grid_id']:
            raise ValueError('Replay grid ID does not match original environment')
        result.append(dict(env_id=row['env_id'],grid_id=row['grid_id'],
            original_episode_success=bool(original['episode_success']),
            structure_valid=bool(original['structure_valid']),
            fresh_tcp_success=bool(row['replay_success']),fresh_replay_passed=bool(row['passed']),
            max_position_difference_m=row['max_position_difference_m'],
            max_orientation_difference_rad=row.get('max_orientation_difference_rad')))
    return dict(passed=bool(replay.get('source_matches_current') and replay.get('passed')
            and all(r['original_episode_success'] and r['structure_valid'] and r['fresh_replay_passed'] for r in result)),
        original_summary_passed=collection.get('passed'),
        original_summary_replay_requested=collection.get('replay_requested',False),
        original_success_count=sum(r['original_episode_success'] for r in result),
        fresh_tcp_success_count=sum(r['fresh_tcp_success'] for r in result),rows=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir',type=Path,required=True)
    parser.add_argument('--output_dir',type=Path,required=True)
    parser.add_argument('--existing',action='store_true',help='Validate existing complete episodes without rewriting them')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--num_envs',type=int,default=4)
    parser.add_argument('--grid_ids',nargs='+',default=['r08_c08','r00_c00','r00_c16','r16_c16'])
    parser.add_argument('--clearance_mm',type=float,choices=[1.,.5,.25,.1],default=.5)
    parser.add_argument('--max_wall_seconds',type=float,default=3600.)
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    args.data_dir,args.output_dir = args.data_dir.resolve(),args.output_dir.resolve()
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    if not args.existing and args.data_dir.exists() and any(args.data_dir.iterdir()):
        parser.error('New collection requires an empty data directory')
    if args.max_wall_seconds<=0 or args.num_envs<1:
        parser.error('Require positive limits')
    args.output_dir.mkdir(parents=True)
    report = dict(state='starting',passed=False,reset_strategy='fresh_process',
        data_dir=str(args.data_dir),steps=[])
    start = time.monotonic()
    def save():
        (args.output_dir/'result.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    def run(name,script,arguments):
        if (args.output_dir/'STOP_REQUESTED').exists():
            raise InterruptedError('Validation stopped between processes')
        command = [sys.executable,'-u',str(project/script),*arguments,'--headless','--device',args.device,
                   '--kit_args=--/renderer/multiGpu/enabled=false']
        report['state']=name
        step=dict(name=name,command=command)
        report['steps'].append(step)
        save()
        with (args.output_dir/(name+'.log')).open('w') as log:
            child = subprocess.run(command,cwd=project,stdout=log,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,timeout=max(.001,args.max_wall_seconds-(time.monotonic()-start)))
        step['returncode']=child.returncode
        save()
    save()
    try:
        if not args.existing:
            run('collection','record_expert_data.py',['--data_dir',str(args.data_dir),
                '--num_envs',str(args.num_envs),'--grid_ids',*args.grid_ids,
                '--clearance_mm',str(args.clearance_mm),'--reset_mode','simulation','--compression','gzip'])
        collection=json.loads((args.data_dir/'collection_summary.json').read_text())
        metadata=json.loads((args.data_dir/'environment_config.json').read_text())
        if metadata.get('action_schema')!='base_absolute_tcp_pose_opening_v2':
            raise ValueError('Precision certification requires absolute TCP V2 data')
        report.update(clearance_mm=metadata['clearance_mm'],action_schema=metadata['action_schema'],
                      source_sha256=metadata['source_sha256'])
        if (len(collection['episodes'])!=collection['num_envs'] or not all(
                e['episode_success'] and e['structure_valid'] for e in collection['episodes'])):
            raise RuntimeError('Original batch incomplete or unsuccessful; labels retained')
        # No parent Kit app is opened. The collection process is fully closed
        # before the replay process starts, including CUDA and native views.
        run('fresh_tcp_replay','test_replay_dataset.py',['--data_dir',str(args.data_dir),
            '--output_dir',str(args.output_dir/'fresh_tcp'),'--command_mode','tcp','--reset_mode','fresh'])
        replay=json.loads((args.output_dir/'fresh_tcp/result.json').read_text())
        report.update(summarize(collection,replay),state='completed',wall_seconds=time.monotonic()-start)
        save()
        print(json.dumps(report,indent=2),flush=True)
        if not report['passed']:
            raise RuntimeError('Batch failed; original recordings and labels retained')
    except BaseException as error:
        report.update(state='error',passed=False,error=str(error),wall_seconds=time.monotonic()-start)
        save()
        raise


if __name__=='__main__':
    main()
