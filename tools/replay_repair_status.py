"""Compact live status of the explicit replay/recollection campaign."""
import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output_dir',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/replay_repair_20261116_001');a=p.parse_args();s=json.loads((a.output_dir/'status.json').read_text())
print(f"{s['state']} | verified {s['verified_total']}/{s['total']} | workers {s.get('worker_slots',2)} | updated {time.time()-s['updated_unix_s']:.0f}s ago")
for label,row in s['by_clearance'].items():print(label,'mm:',row['states'])
eta=s.get('estimated_original_replay_remaining_s')
if eta is not None:print(f'Original-replay-only ETA: {eta/60:.1f} min (excludes repair/recollection)')
for j in s['jobs']:
 if j['state'] in ('running','external_benchmark'):print('active',j['id'],j['kind'],j['clearance_mm'],'mm',len(j['cases']),'envs',j.get('progress',{}))
if s.get('error'):print('ERROR:',s['error'])
