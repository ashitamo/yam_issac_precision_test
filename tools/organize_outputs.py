"""Move smoke/deferred artifacts to temp; preserve important runtime paths."""
import argparse,json,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
KEEP={'README.md','absolute_tcp_v2','splits_loader_v1','ubuntu_validation_20261112',
      'multiclearance_pose_v3_20261113_001','policy_pose_v3_c0p50_seed0_20261113_001',
      'recollections_failed_grids_20261114_001','stop_for_container_restart_20261114.json',
      'resume_after_container_restart_20261114.json','reports','archives','wandb','collection_logs','launch_logs','artifact_relocations_20261114.json'}

def destination(name):
    if name in KEEP:return None
    if name=='data_cleanup_20261113_001' or name.startswith(('data_cleanup_plan','output_cleanup_')):return ROOT/'outputs/archives'/name
    if name.startswith(('policy_pilot_c0p50','policy_pilot_parallel','rollout_preview_')):return ROOT/'temp/deferred'/name
    if name.startswith(('train_official_','upstream_policy_validation','c0p50_warning_center_pilot')) or ('integration' in name):return ROOT/'temp/smoke'/name
    if name=='acceptance_warning_unit_20261114_002.log':return ROOT/'outputs/reports'/name
    if any(s in name for s in ('unit_','training_unit','regression')):return ROOT/'temp/test_logs'/name
    if name.startswith(('grid_center_initial_pose_rejected','recording_compression_benchmark')):return ROOT/'temp/benchmarks'/name
    if name.startswith('acceptance_warning_c'):return ROOT/'outputs/recollections_failed_grids_20261114_001'/name
    if name.startswith('collection_') and name.endswith(('.log','_launch.json')) or name.startswith('collection_c0p50'):
        return ROOT/'outputs/collection_logs'/name
    if name.startswith(('policy_pose_v3_parallel','multiclearance_pose_v3_')) and name.endswith('.log'):return ROOT/'outputs/launch_logs'/name
    if name.endswith('.json'):return ROOT/'outputs/reports'/name
    return None

def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');args=p.parse_args()
    plan=[]
    for source in sorted((ROOT/'outputs').iterdir()):
        dest=destination(source.name)
        if dest is not None:plan.append((source,dest))
    smoke=ROOT/'data/c0p50_warning_center_pilot_20261113_001'
    if smoke.exists():plan.append((smoke,ROOT/'temp/smoke/data'/smoke.name))
    result={'created_unix_s':time.time(),'operation':'move only; no deletion','moves':[]}
    for source,dest in plan:
        if source.is_symlink() or dest.exists():raise RuntimeError('Unexpected source/destination: '+str(source))
        files=[x for x in source.rglob('*') if x.is_file()] if source.is_dir() else [source]
        result['moves'].append({'old':str(source.relative_to(ROOT)),'new':str(dest.relative_to(ROOT)),'bytes':sum(x.stat().st_size for x in files)})
    result['total_bytes']=sum(x['bytes'] for x in result['moves'])
    if args.apply:
        manifest=ROOT/'outputs/artifact_relocations_20261114.json'
        if manifest.exists():raise RuntimeError('Cleanup already recorded; inspect before another apply')
        manifest.write_text(json.dumps(dict(result,state='planned'),indent=2)+'\n')
        for source,dest in plan:
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(source),str(dest));assert dest.exists() and not source.exists()
        manifest.write_text(json.dumps(dict(result,state='completed'),indent=2)+'\n')
    print(json.dumps({'entries':len(plan),'GiB_moved':round(result['total_bytes']/1024**3,2),'applied':args.apply}))
if __name__=='__main__':main()
