"""Read-only command/tracking/grasp diagnostics for final9 rollout failures."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,h5py
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from env_task import peg_geometry
from env_workspace_grid import get_grid_point

def main():
 source=ROOT/'outputs/c0p50_DP_seed0_20261118_fast16/train60000/rollout_results/step_060000';report=json.loads((source/'summary.json').read_text());trace=[json.loads(x) for x in next(source.glob('attempt_*/video_trace.jsonl')).read_text().splitlines()];out=ROOT/'outputs/reports/fast16_analysis_20261118';out.mkdir(exist_ok=True,parents=True)
 folder=ROOT/'data/c0p50_grasped_center_fast_grid16_20261118';entries={e['grid_id']:e for e in json.loads((folder/'manifest.json').read_text())['episodes']};results=[]
 for i,row in enumerate(report['rows']):
  if row['task_success']:continue
  g=row['grid_id'];t=np.array([x['simulation_s'][i] for x in trace]);tcp=np.array([x['tcp'][i] for x in trace]);cmd=np.array([x['actions'][i] for x in trace]);peg=np.array([x['peg'][i] for x in trace]);opening=np.array([x['opening'][i][0] for x in trace]);window=t>t[-1]-2
  relative=Rotation.from_quat(tcp[:,3:]).inv().apply(peg[:,:3]-tcp[:,:3]);slip=np.linalg.norm(relative-relative[0],axis=1)*1000;axis=Rotation.from_quat(peg[:,3:]).apply([0,0,1]);tilt=np.degrees(np.arccos(np.clip(np.abs(axis[:,2]),0,1)));tracking=np.linalg.norm(cmd[:,:3]-tcp[:,:3],axis=1)*1000;hole=np.array(get_grid_point(g)['hole_position_m'])+[0,0,.032]
  geom=[peg_geometry(p[:3],a,hole,.004992666880,.009) for p,a in zip(peg,axis)];gap=np.array([x['tip'][2]-hole[2] for x in geom])*1000;xy=np.array([np.nan if x['axis_xy_error'] is None else x['axis_xy_error']*1000 for x in geom]);tilted=np.flatnonzero(tilt>5)
  with h5py.File(folder/entries[g]['file']) as f:ref_time=f['time/episode_s'][:];ref_tcp=f['obs/ee_pose_base'][:]
  result=dict(grid_id=g,progress=row['progress'],final_tip_gap_mm=float(gap[-1]),final_axis_xy_mm=float(xy[-1]) if np.isfinite(xy[-1]) else None,final_tilt_deg=float(tilt[-1]),final_tcp_m=tcp[-1,:3].tolist(),final_command_m=cmd[-1,:3].tolist(),last2s_tracking_mean_mm=float(tracking[window].mean()),last2s_command_span_mm=float(np.linalg.norm(np.ptp(cmd[window,:3],axis=0))*1000),last2s_actual_span_mm=float(np.linalg.norm(np.ptp(tcp[window,:3],axis=0))*1000),max_grasp_relative_displacement_mm=float(slip.max()),first_tilt_above5_s=float(t[tilted[0]]) if len(tilted) else None)
  if len(tilted):
   j=int(tilted[0]);result['at_first_tilt_above5']=dict(actual_opening_mm=float(opening[j]*1000),command_opening_mm=float(cmd[j,7]*1000),tip_gap_mm=float(gap[j]),axis_xy_mm=float(xy[j]),relative_displacement_mm=float(slip[j]),tracking_mm=float(tracking[j]))
  # Explicitly diagnostic: these labels do not alter any scoring.
  result['observation']='Contact-region tilt and grasp-relative displacement;opening command remained closed' if len(tilted) else 'Grasp retained;high-position noncompletion with varying targets,not a perfectly constant action'
  results.append(result)
  fig,axes=plt.subplots(6,1,figsize=(11,14),sharex=True)
  for j,label in enumerate(['X','Y','Z']):
   axes[j].plot(t,cmd[:,j]*1000,label='Policy target',lw=.8);axes[j].plot(t,tcp[:,j]*1000,label='Actual TCP',lw=.8);axes[j].plot(ref_time,ref_tcp[:,j]*1000,'--',label='Expert (clock reference)',lw=.8);axes[j].set_ylabel(label+' (mm)');axes[j].grid(alpha=.25)
  axes[0].legend(loc='upper right');axes[3].plot(t,gap,label='Peg-tip gap');axes[3].plot(t,xy,label='Axis XY error');axes[3].axhline(0,color='k',lw=.5);axes[3].set_ylabel('Hole geometry (mm)');axes[3].legend();axes[4].plot(t,tracking,label='Target tracking');axes[4].plot(t,slip,label='Grasp-relative change');axes[4].set_ylabel('Distance (mm)');axes[4].legend();axes[5].plot(t,opening*1000,label='Actual opening');axes[5].plot(t,cmd[:,7]*1000,label='Command opening');axes[5].set_ylabel('Opening (mm)');axes[5].set_xlabel('Policy time after handoff (s)');axes[5].legend();fig.suptitle(g+' | final9 failure audit | expert clock is not a state-matched target');fig.tight_layout();fig.savefig(out/f'{g}_tracking.png',dpi=150);plt.close(fig)
 (out/'failed9_diagnostics.json').write_text(json.dumps(dict(scope='Original final9 rollout;post-step TCP tracking;no causal attribution from clock alignment alone',rows=results),indent=2)+'\n');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
