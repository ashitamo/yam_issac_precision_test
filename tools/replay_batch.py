"""Fresh-process batched absolute-TCP compatibility replay; sources stay read-only."""
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def save(path,value):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(path)

def main():
 from isaaclab.app import AppLauncher
 p=argparse.ArgumentParser(description=__doc__);AppLauncher.add_app_launcher_args(p)
 p.add_argument('--request',type=Path,required=True);p.add_argument('--output_dir',type=Path,required=True)
 p.add_argument('--solver_iterations',type=int,default=16);a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
 import numpy as np,h5py
 request=json.loads(a.request.read_text());cases=request['cases'];episodes=[]
 for row in cases:
  file=Path(row['file']);before=file.stat()
  with h5py.File(file,'r') as f:
   if not f.attrs['complete'] or not f.attrs['episode_success']:raise ValueError('Source must be complete and successful')
   meta=json.loads(f.attrs['metadata_json']);actions=f['actions/tcp_pose_absolute'][:]
   episodes.append(dict(metadata=meta,actions=actions,reference_tcp=f['obs/ee_pose_base'][:],reference_peg=f['privileged/peg_pose_base'][:],duration=float(f['time/observation_s'][-1]-f['time/observation_s'][0]),file=str(file),stat=(before.st_size,before.st_mtime_ns)))
  if meta['grid_id']!=row['grid_id'] or meta['clearance_mm']!=request['clearance_mm']:raise ValueError('Wrong source case')
  contract=hashlib.sha256(json.dumps(dict(config=meta['environment_config'],robot=meta['robot_config'],servo=meta['servo_period_s'],physics=meta['physics_dt_s']),sort_keys=True).encode()).hexdigest()
  if contract!=request['contract_sha256']:raise ValueError('Mixed physical contracts')
 import env_config as cfg
 meta=episodes[0]['metadata']
 for key,value in meta['environment_config'].items():
  if isinstance(value,(int,float,bool)) or value is None:setattr(cfg,key,value)
  elif isinstance(value,list) and all(isinstance(x,(int,float)) for x in value):setattr(cfg,key,tuple(value))
 cfg.SCENE_MIN_POSITION_ITERATIONS=a.solver_iterations;cfg.PEG_POSITION_ITERATIONS=a.solver_iterations
 joints=meta['robot_config']['initial_joint_positions'];cfg.INITIAL_ARM_JOINT_POSITIONS=tuple(joints[f'joint{i}'] for i in range(1,7))
 report=dict(state='starting',scope='cross_runtime_batch_compatibility_not_original_source_certificate',num_envs=len(cases),device=a.device,clearance_mm=request['clearance_mm'],solver_iterations=a.solver_iterations,cameras=False,started_unix_s=time.time(),rows=[])
 report['evaluation_sources']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in meta['source_sha256']}
 save(out/'status.json',report);a.enable_cameras=False;launcher=AppLauncher(a)
 try:
  import torch
  from scipy.spatial.transform import Rotation
  from env_yam import create_simulation,ParallelYamScene,YamPickInsertEnv,CartesianYamEnv,close_simulation
  from env_task import peg_geometry,contact_gate_pass
  np.random.seed(meta['seed']);torch.manual_seed(meta['seed']);start=time.perf_counter()
  sim=create_simulation(a.device);holes=[e['metadata']['initial_state']['privileged']['hole_position_base'] for e in episodes]
  scene=ParallelYamScene(sim,len(cases),request['clearance_mm'],holes);sim.reset()
  if not all(x['passed'] for x in scene.validate_workpiece_colliders()):raise RuntimeError('Collider check failed')
  low=YamPickInsertEnv(scene,request['clearance_mm'],control_period_s=meta['servo_period_s'],max_episode_seconds=max(e['duration'] for e in episodes)+1.)
  env=CartesianYamEnv(low);low.include_diagnostics=False;low.lean_step=True;env.capture_servo_trace=False
  obs,_=env.reset(reset_mode='simulation')
  if meta.get('expert_profile') in ('grasped_center_v2','grasped_center_fast_v3','grasped_direct_v4'):
   from expert_grasped_start import initialize_grasped
   low.lean_step=False
   obs,report['start_condition']=initialize_grasped(env,request['clearance_mm'],start_profile='grid_center')
  origin=low.global_steps;deadlines={};results={};traces=[]
  for i,e in enumerate(episodes):
   initial=e['metadata']['initial_state'];e['initial_tcp_error_m']=float(np.linalg.norm(obs['ee_pose_base'][i,:3].cpu().numpy()-np.array(initial['ee_pose_base'][:3])))
   np.testing.assert_allclose(obs['joint_position'][i].cpu(),initial['joint_position'],atol=1e-6,rtol=0)
   np.testing.assert_allclose(obs['privileged']['peg_pose_base'][i].cpu(),initial['privileged']['peg_pose_base'],atol=2e-5,rtol=0)
   deadline=round(e['duration']/low.physics_dt);deadlines.setdefault(deadline,[]).append(i)
   e['max_tcp_error_m']=0.;e['max_peg_error_m']=0.;e['first_peg_divergence_s']=None
  setup=time.perf_counter()-start;start=time.perf_counter();report.update(state='running',setup_wall_s=setup);save(out/'status.json',report)
  def snapshot(i,current):
   e=episodes[i];pose=current['privileged']['peg_pose_base'][i].cpu().numpy();tcp=current['ee_pose_base'][i].cpu().numpy()
   metric=peg_geometry(pose[:3],Rotation.from_quat(pose[3:]).apply([0,0,1]),np.array(holes[i])+[0,0,cfg.WORKPIECE_HEIGHT_M],scene.hole_radius_m,low.peg_diameter)
   passed=bool(low.success[i]) and metric['geometry_inside'] and metric['depth']>=cfg.INSERTION_SUCCESS_DEPTH_M
   results[i]=dict(grid_id=cases[i]['grid_id'],source_file=e['file'],task_success=bool(passed),reason=low.reasons[i] or 'recording_deadline_without_success',recorded_duration_s=e['duration'],final_depth_m=metric['depth'],final_tilt_deg=metric['tilt_deg'],final_axis_error_m=metric['axis_xy_error'],final_tcp=tcp.tolist(),final_peg=pose.tolist(),initial_tcp_error_m=e['initial_tcp_error_m'],geometry_warning=not contact_gate_pass(float(low.max_radial_violation[i]),float(low.max_bottom_penetration[i])),max_radial_violation_m=float(low.max_radial_violation[i]),max_bottom_penetration_m=float(low.max_bottom_penetration[i]),source_unchanged=Path(e['file']).stat().st_size==e['stat'][0] and Path(e['file']).stat().st_mtime_ns==e['stat'][1])
  def observer(dt,current):
   for i in deadlines.get(low.global_steps-origin,[]):snapshot(i,current)
  total=max(len(e['actions']) for e in episodes)
  for tick in range(total):
   if (out/'STOP_REQUESTED').exists():raise InterruptedError('Replay stopped')
   actions=np.stack([e['actions'][min(tick,len(e['actions'])-1)] for e in episodes]);before=low.global_steps-origin
   observe=observer if any(before<n<=before+round(env.period/low.physics_dt) for n in deadlines) else None
   obs,_,_,_,info=env.step(torch.as_tensor(actions,device=sim.device),physics_observer=observe)
   np.testing.assert_array_equal(info['policy_action'].cpu().numpy(),actions)
   tcp=obs['ee_pose_base'].cpu().numpy();peg=obs['privileged']['peg_pose_base'].cpu().numpy();traces.append(np.concatenate([tcp,peg],axis=1))
   for i,e in enumerate(episodes):
    if tick>=len(e['actions']):continue
    j=min(tick+1,len(e['reference_tcp'])-1);e['max_tcp_error_m']=max(e['max_tcp_error_m'],float(np.linalg.norm(tcp[i,:3]-e['reference_tcp'][j,:3])))
    d=float(np.linalg.norm(peg[i,:3]-e['reference_peg'][j,:3]));e['max_peg_error_m']=max(e['max_peg_error_m'],d)
    if d>.001 and e['first_peg_divergence_s'] is None:e['first_peg_divergence_s']=(tick+1)*env.period
   if tick%30==0:report.update(tick=tick+1,total_ticks=total,wall_s=time.perf_counter()-start,finished_cases=len(results));save(out/'status.json',report)
  if len(results)!=len(cases):raise RuntimeError('Missing exact recording deadline snapshots')
  for i,row in results.items():
   e=episodes[i];row.update({k:e[k] for k in ('max_tcp_error_m','max_peg_error_m','first_peg_divergence_s')})
   if not row['source_unchanged']:raise RuntimeError('Source changed during replay')
  np.savez_compressed(out/'boundary_trace.npz',trace=np.stack(traces))
  wall=time.perf_counter()-start;report.update(state='completed',wall_s=wall,total_wall_s=setup+wall,episodes_per_second=len(cases)/wall,rows=[results[i] for i in range(len(cases))],passed=sum(x['task_success'] for x in results.values()),failed=sum(not x['task_success'] for x in results.values()),finished_unix_s=time.time());save(out/'status.json',report)
 except BaseException as error:
  report.update(state='stopped' if isinstance(error,InterruptedError) else 'error',error=str(error),traceback=traceback.format_exc());save(out/'status.json',report);raise
 finally:
  from env_yam import close_simulation
  close_simulation(launcher.app)
if __name__=='__main__':main()
