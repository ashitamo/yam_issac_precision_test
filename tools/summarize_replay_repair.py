"""Publish a compact final audit only after every requested grid is verified."""
import argparse,csv,json,time,re
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--test_log',type=Path);a=p.parse_args();out=a.output_dir.resolve();s=json.loads((out/'status.json').read_text());inventory=json.loads((out/'inventory.json').read_text())
 if s['state']!='completed' or s['verified_total']!=1156 or any(not c['state'].startswith('verified_') for c in s['cases'].values()):raise ValueError('Campaign still incomplete; no final success report published')
 unchanged=[]
 for group in inventory['groups']:
  for case in group['cases']:
   stat=Path(case['file']).stat()
   if stat.st_size!=case['bytes'] or stat.st_mtime_ns!=case['mtime_ns']:unchanged.append(case['file'])
 if unchanged:raise RuntimeError('Original files changed: '+str(unchanged))
 report=dict(state='completed',expected=1156,verified=1156,runtime_profile=s['runtime_profile'],worker_slots=s.get('worker_slots',2),original_files_unchanged=True,by_clearance={},campaign_elapsed_s=s['finished_unix_s']-s['started_unix_s'],started_unix_s=s['started_unix_s'],finished_unix_s=s['finished_unix_s'],worker_seconds_by_kind={},expert_failures=0,replacement_replay_failures=0,coverage_manifest=str(out/'coverage_manifest.json'))
 report['expert_repair_positions']=sum(any(h['kind']=='engineering_repair_requested' for h in c['history']) for c in s['cases'].values())
 report['expert_repair_profiles']=sorted({c['expert_profile'] for c in s['cases'].values() if c.get('expert_profile')})
 report['worker_seconds_timing_scope']='Replay: timed simulation loop. Recollection: process wall including setup/bookkeeping. These overlap and are not additive campaign elapsed time.'
 if a.test_log:
  log=a.test_log.read_text();match=re.search(r'Ran (\d+) tests',log)
  if not match or '\nOK\n' not in log or 'FAILED (' in log:raise ValueError('Test log does not certify a passing suite')
  report['unit_tests_passed']=int(match.group(1))
 rows=[];fresh_tcp=[];fresh_peg=[]
 for label in ('1.00','0.50','0.25','0.10'):
  cases=sorted((c for c in s['cases'].values() if f"{c['clearance_mm']:.2f}"==label),key=lambda c:c['grid_id']);retained=sum(c['state']=='verified_original' for c in cases)
  report['by_clearance'][label]=dict(original_retained=retained,original_replay_failures=289-retained,verified_replacements=289-retained,verified_total=289)
  for c in cases:
   original=next(h['result'] for h in c['history'] if h['kind']=='replay_original');collections=[h for h in c['history'] if h['kind']=='recollect'];replays=[h['result'] for h in c['history'] if h['kind']=='replay_replacement']
   ef=sum(not h['episode_success'] for h in collections);rf=sum(not h['task_success'] for h in replays);report['expert_failures']+=ef;report['replacement_replay_failures']+=rf
   if replays:fresh_tcp.append(replays[-1]['max_tcp_error_m']);fresh_peg.append(replays[-1]['max_peg_error_m'])
   rows.append(dict(clearance_mm=label,grid_id=c['grid_id'],original_replay_success=original['task_success'],original_file=c['file'],selected_file=c['selected_file'],recollection_attempts=len(collections),expert_failures=ef,replacement_replay_failures=rf,original_max_tcp_error_m=original['max_tcp_error_m'],original_max_peg_error_m=original['max_peg_error_m'],validation=c['validation']))
 for j in s['jobs']:report['worker_seconds_by_kind'][j['kind']]=report['worker_seconds_by_kind'].get(j['kind'],0)+j.get('wall_s',0)
 events=[]
 for j in s['jobs']:
  if j['state']!='completed':raise ValueError('Unfinished job in completed campaign')
  events.extend([(j['started_unix_s'],len(j['cases'])),(j['finished_unix_s'],-len(j['cases']))])
 active=peak=0
 for _,delta in sorted(events,key=lambda x:(x[0],x[1])):active+=delta;peak=max(peak,active)
 report.update(peak_simultaneous_envs=peak,fresh_replay_max_tcp_error_m=max(fresh_tcp,default=0),fresh_replay_max_peg_error_m=max(fresh_peg,default=0),note='Worker times overlap; original GPU192 labels are untouched. Certificate applies to the recorded CPU16 batch contexts, not arbitrary backends.')
 reports=out.parent/'reports';reports.mkdir(exist_ok=True);dest=reports/'replay_repair_20261116.json';dest.write_text(json.dumps(report,indent=2)+'\n')
 with (reports/'replay_repair_20261116_grid_results.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
