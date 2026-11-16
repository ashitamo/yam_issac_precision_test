"""Adopt a running pilot and launch queued peers without restarting training."""
import argparse,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def save(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)

def alive(pid):
    if not pid:return False
    try:
        stat=Path(f'/proc/{pid}/stat').read_text()
        return stat.rsplit(')',1)[1].split()[0]!='Z'
    except OSError:return False

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--queue_dir',type=Path,required=True);args=parser.parse_args()
    out=args.queue_dir.resolve();path=out/'status.json';q=read(path)
    previous=q['pid']
    if alive(previous):raise RuntimeError('Previous supervisor still alive; refusing duplicate ownership')
    q.update(pid=os.getpid(),mode='parallel',state='running',previous_supervisor_pid=previous)
    children={};save(path,q)
    for job in q['jobs']:
        if job['state']=='queued' and not (out/'STOP_REQUESTED').exists():
            if (out/job['algorithm']).exists():raise RuntimeError('Queued output already exists; inspect before restarting')
            with (out/(job['algorithm']+'.log')).open('x') as log:
                child=subprocess.Popen(job['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            children[job['algorithm']]=child
            job.update(state='running',pid=child.pid,started_unix_s=time.time());save(path,q)
        elif job['state']=='running':
            if not alive(job.get('pid')):raise RuntimeError('Adopted training process is not alive')
            cmd=Path(f"/proc/{job['pid']}/cmdline").read_bytes()
            if not any(name in cmd for name in (b'train_policy.py',b'train_pose_policy.py')) or str(out/job['algorithm']).encode() not in cmd:raise RuntimeError('Unexpected adopted process')
    while True:
        pending=False
        for job in q['jobs']:
            if job['state']!='running':continue
            alg=job['algorithm'];child=children.get(alg)
            live=child.poll() is None if child else alive(job.get('pid'))
            if live:
                pending=True
                if (out/'STOP_REQUESTED').exists():
                    folder=out/alg;folder.mkdir(exist_ok=True);(folder/'STOP_REQUESTED').touch()
            else:
                status=read(out/alg/'status.json');good=status.get('state')=='completed'
                job.update(state='completed' if good else ('stopped' if status.get('state')=='stopped' else 'failed'),
                    finished_unix_s=time.time(),returncode=child.returncode if child else (0 if good else None))
        save(path,q)
        if not pending:break
        time.sleep(5)
    q['state']='completed' if all(j['state']=='completed' for j in q['jobs']) else 'completed_with_errors'
    save(path,q)
if __name__=='__main__':main()
