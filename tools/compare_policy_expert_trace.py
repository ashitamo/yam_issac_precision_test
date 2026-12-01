"""Locate first sustained clock-aligned rollout discrepancy; diagnostic, not causal proof."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import h5py,numpy as np
from scipy.spatial.transform import Rotation

def first_sustained(rows,key,limit,count=3):
    for i in range(len(rows)-count+1):
        if all(r[key]>limit for r in rows[i:i+count]):return dict(tick=rows[i]['tick'],time_s=rows[i]['command_time_s'],expert_stage=rows[i]['expert_stage'],value=rows[i][key],threshold=limit,sustained_samples=count)
    return None

def main():
 p=argparse.ArgumentParser();p.add_argument('--rollout_dir',type=Path,required=True);p.add_argument('--episode',type=Path,required=True);a=p.parse_args()
 trace=[json.loads(l) for l in (a.rollout_dir/'diagnostic_trace.jsonl').read_text().splitlines()]
 with h5py.File(a.episode,'r') as f:
    action=f['actions/tcp_pose_absolute'][:];tcp=f['obs/ee_pose_base'][:];opening=f['obs/gripper_opening'][:];peg=f['privileged/peg_pose_base'][:];clock=f['time/episode_s'][:];meta=json.loads(f.attrs['metadata_json'])
 stagefile=a.episode.parent.parent/'expert_diagnostics/batch_000'/f"env_{meta['env_id']:03d}"/'pick_insert_result.json';stages=json.loads(stagefile.read_text())['stages'];ends=np.cumsum([s['duration_s'] for s in stages]);rows=[]
 for r in trace:
    t=r['tick']
    if t>=len(action):break
    command=np.array(r['action']);actual=np.array(r['tcp']);obj=np.array(r['peg']);reference=action[t]
    rows.append(dict(tick=t,command_time_s=float(clock[t]),expert_stage=stages[min(int(np.searchsorted(ends,clock[t],side='right')),len(stages)-1)]['stage'],command_xyz_mm=float(np.linalg.norm(command[:3]-reference[:3])*1000),command_rotation_deg=float((Rotation.from_quat(command[3:7]).inv()*Rotation.from_quat(reference[3:7])).magnitude()*180/np.pi),command_opening_mm=float(abs(command[7]-reference[7])*1000),tcp_xyz_mm=float(np.linalg.norm(actual[:3]-tcp[t+1,:3])*1000),peg_xyz_mm=float(np.linalg.norm(obj[:3]-peg[t+1,:3])*1000),actual_opening_mm=float(abs(actual[7]-opening[t+1,0])*1000)))
 result=dict(scope='Clock-aligned first discrepancy from recorded expert, not proof of failure cause; 3 consecutive30Hz samples',reference=str(a.episode.resolve()),first={key:first_sustained(rows,key,limit) for key,limit in [('command_xyz_mm',1.),('command_rotation_deg',.5),('command_opening_mm',1.),('tcp_xyz_mm',1.),('peg_xyz_mm',1.),('actual_opening_mm',1.)]},rows=rows)
 (a.rollout_dir/'expert_comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['first'],indent=2))
if __name__=='__main__':main()
