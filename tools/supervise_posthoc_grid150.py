"""Aggregate and supervise two GPU rollout lanes plus full validation/publication."""
import sys,time,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from tools.run_policy_rollouts import read,save
OUT=ROOT/'outputs/direct_grid150_posthoc_20261119';TMP=ROOT/'temp/direct_grid150_posthoc_20261119'
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1][0] not in ('Z','X')
 except (FileNotFoundError,IndexError):return False

def main():
 jobs=read(OUT/'inventory.json')['jobs']
 while True:
  roles=read(OUT/'processes.json');val=sum(read(OUT/j['tag']/f"epoch_{j['epoch']:03d}/validation.json").get('state')=='completed' for j in jobs);roll={tag:sum(read(OUT/j['tag']/f"epoch_{j['epoch']:03d}/rollout/summary.json").get('state')=='completed' for j in jobs if j['tag']==tag) for tag in ['c0p50','c1p00']};cursor=read(OUT/'publish_cursor.json');pub=sum(bool(cursor.get(f"{j['tag']}/{j['epoch']}",{}).get('validation'))+bool(cursor.get(f"{j['tag']}/{j['epoch']}",{}).get('rollout')) for j in jobs)
  done={'validation':val==40,'rollout_c0p50':roll['c0p50']==20,'rollout_c1p00':roll['c1p00']==20,'publish':pub==80 and read(OUT/'publication_status.json').get('state')=='completed'}
  lanes={t:read(OUT/f'rollout_status_{t}.json') for t in roll}
  if not lanes['c0p50']:lanes['c0p50']=read(OUT/'rollout_status.json')
  episodes=sum(roll.values())*289
  for tag,lane in lanes.items():
   if lane.get('state')=='running' and not (OUT/tag/f"epoch_{lane['epoch']:03d}/rollout/summary.json").exists():episodes+=lane.get('completed',0)
  progress=dict(state='completed' if all(done.values()) else 'running',checkpoints=40,full_val_completed=val,full289_completed=sum(roll.values()),completed_by_clearance=roll,episodes_completed=episodes,episodes_total=11560,published_events=pub,publication_events_total=80,validation=read(OUT/'validation_status.json'),rollout_lanes=lanes,processes=roles,updated_unix_s=time.time())
  if (OUT/'STOP_REQUESTED').exists():progress['state']='stop_requested';save(OUT/'status.json',progress);return
  save(OUT/'status.json',progress)
  if all(done.values()):return
  for key,r in roles.items():
   if done[key] or r.get('pending_switch') or alive(r['pid']):continue
   attempt=r.get('restarts',0)+1
   if attempt>3:progress.update(state='error',error=f'{key} failed after3 restarts');save(OUT/'status.json',progress);return
   phase=r['phase'];error=OUT/(f"rollout_error_{r['tag']}.json" if phase=='rollout' else f'{phase}_error.json')
   if error.exists():error.rename(TMP/f'{key}_error_attempt{attempt}.json')
   cmd=[str(ROOT/'tools/python_lab21.sh'),'-u',str(ROOT/'tools/posthoc_direct_grid150.py'),phase]
   if phase=='rollout':cmd+=['--batch_envs','32','--tag',r['tag'],'--device',r['device']]
   with (TMP/f'{key}_restart{attempt}.log').open('a') as log:p=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   # Merge with concurrent boundary-switch updates.
   latest=read(OUT/'processes.json');latest[key].update(pid=p.pid,restarts=attempt);save(OUT/'processes.json',latest)
  time.sleep(5)
if __name__=='__main__':main()
