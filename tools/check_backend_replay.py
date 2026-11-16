"""Explicit cross-backend replay probe; never a same-source replay certificate."""
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def save(path,value):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(path)
def main():
 from isaaclab.app import AppLauncher
 p=argparse.ArgumentParser(description=__doc__);AppLauncher.add_app_launcher_args(p)
 p.add_argument('--command_mode',choices=['tcp','joint'],default='tcp')
 p.add_argument('--runtime_profile',choices=['reference_gpu192','fast_cpu16','fast_cpu32'])
 p.add_argument('--solver_iterations',type=int,choices=[4,8,16,32,64,96,128,192])
 p.add_argument('--episode',type=Path,required=True);p.add_argument('--output_dir',type=Path,required=True)
 args=p.parse_args()
 from simulation_runtime import resolve_runtime
 args.device,args.solver_iterations=resolve_runtime(args.runtime_profile,args.device,args.solver_iterations)
 out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
 import h5py,numpy as np
 with h5py.File(args.episode,'r') as f:
  meta=json.loads(f.attrs['metadata_json']);success=bool(f.attrs['episode_success']);complete=bool(f.attrs['complete'])
  action=f['actions/tcp_pose_absolute'][:];tcp=f['obs/ee_pose_base'][:];peg=f['privileged/peg_pose_base'][:];times=f['time/observation_s'][:]
  opening=f['obs/gripper_opening'][:]
  native=f['servo/native_joint_position_targets'][:] if args.command_mode=='joint' else None
  feedforward=f['servo/feedforward_effort'][:] if args.command_mode=='joint' else None
  drive_limits=f['servo/drive_effort_limits'][:] if args.command_mode=='joint' else None
 if not complete or not success:raise ValueError('Probe requires an immutable complete successful source episode')
 from dataset_v2 import inspect_episode
 from grid_splits import load_manifest
 points={x['grid_id']:x for x in load_manifest()['points']}
 inspect_episode(args.episode,dict(grid_id=meta['grid_id'],episode_success=success,transitions=len(action)),points[meta['grid_id']],meta['clearance_mm'])
 import env_config as cfg
 for key,value in meta['environment_config'].items():
  if isinstance(value,(int,float,bool)) or value is None:setattr(cfg,key,value)
  elif isinstance(value,list) and all(isinstance(x,(int,float)) for x in value):setattr(cfg,key,tuple(value))
 if args.solver_iterations is not None:
  cfg.SCENE_MIN_POSITION_ITERATIONS=args.solver_iterations;cfg.PEG_POSITION_ITERATIONS=args.solver_iterations
 joints=meta['robot_config']['initial_joint_positions'];cfg.INITIAL_ARM_JOINT_POSITIONS=tuple(joints[f'joint{i}'] for i in range(1,7))
 cfg.INITIAL_POSE_PROFILE=meta['environment_config'].get('INITIAL_POSE_PROFILE','recorded')
 sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in meta['source_sha256']}
 report={'state':'starting','scope':'cross_backend_compatibility_not_same_source_certificate','episode':str(args.episode.resolve()),'source_episode_success':success,'command_mode':args.command_mode,'clearance_mm':meta['clearance_mm'],'grid_id':meta['grid_id'],'simulation_device':args.device,'recorded_device':meta['device'],'requested_solver_iterations':args.solver_iterations,'recorded_solver_iterations':meta['environment_config'].get('SCENE_MIN_POSITION_ITERATIONS'),'source_matches_current':sources==meta['source_sha256'],'recorded_sources':meta['source_sha256'],'evaluation_sources':sources,'metadata_sha256':hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest(),'source_file_bytes':args.episode.stat().st_size,'source_file_mtime_ns':args.episode.stat().st_mtime_ns,'started_unix_s':time.time()}
 save(out/'status.json',report);args.enable_cameras=True;launcher=AppLauncher(args)
 try:
  import torch
  from scipy.spatial.transform import Rotation
  from env_yam import create_simulation,ParallelYamScene,YamPickInsertEnv,CartesianYamEnv
  from env_dataset import WristCameraBatch
  from env_task import peg_geometry
  from isaaclab import sim as sim_utils
  np.random.seed(meta['seed']);torch.manual_seed(meta['seed'])
  sim=create_simulation(args.device);light=sim_utils.DomeLightCfg(intensity=cfg.LIGHT_INTENSITY);light.func('/World/Light',light)
  hole=np.array(meta['initial_state']['privileged']['hole_position_base'])
  scene=ParallelYamScene(sim,1,meta['clearance_mm'],[hole]);camera=WristCameraBatch([x+'/YAM/Geometry/world/base' for x in scene.scene.env_prim_paths]);sim.reset()
  if not all(x['passed'] for x in scene.validate_workpiece_colliders()):raise RuntimeError('Collider check failed')
  low=YamPickInsertEnv(scene,meta['clearance_mm'],control_period_s=meta['servo_period_s'],max_episode_seconds=60.)
  env=CartesianYamEnv(low);obs,_=env.reset(reset_mode='simulation')
  initial=meta['initial_state'];np.testing.assert_allclose(obs['joint_position'][0].cpu(),initial['joint_position'],atol=1e-7,rtol=0)
  np.testing.assert_allclose(obs['privileged']['peg_pose_base'][0].cpu(),initial['privileged']['peg_pose_base'],atol=2e-6,rtol=0)
  for _ in range(8):camera.capture(sim,0.,force=True)
  physics_origin=low.global_steps;steps=np.rint((times-times[0])/low.physics_dt).astype(int);lookup={int(n):i for i,n in enumerate(steps)}
  samples={0:{'tcp':obs['ee_pose_base'][0].cpu().numpy().copy(),'peg':obs['privileged']['peg_pose_base'][0].cpu().numpy().copy()}}
  phases={'camera_s':0.,'step_s':0.};start=time.perf_counter()
  def capture():
   t=time.perf_counter();camera.capture(sim,low.global_steps*low.physics_dt);phases['camera_s']+=time.perf_counter()-t
  def observer(dt,current):
   index=lookup.get(low.global_steps-physics_origin)
   if index is not None:
    capture();samples[index]={'tcp':current['ee_pose_base'][0].cpu().numpy().copy(),'peg':current['privileged']['peg_pose_base'][0].cpu().numpy().copy()}
  report['state']='running';save(out/'status.json',report)
  replay_commands=action if args.command_mode=='tcp' else native
  for tick,a in enumerate(replay_commands):
   if (out/'STOP_REQUESTED').exists():raise InterruptedError('Probe stopped')
   t=time.perf_counter()
   if args.command_mode=='tcp':
    obs,_,_,_,info=env.step(torch.as_tensor(a[None],device=sim.device),physics_observer=observer)
    np.testing.assert_array_equal(info['policy_action'][0].cpu().numpy(),a)
   else:
    targets=torch.as_tensor(a[None],device=sim.device);ff=torch.as_tensor(feedforward[tick:tick+1],device=sim.device);limits=torch.as_tensor(drive_limits[tick:tick+1],device=sim.device)
    total_opening=(-2*targets[:,scene.robot.gripper_joint_indices].mean(dim=1)-scene.robot.config.gripper_contact_overlap_m).clamp(0.,scene.robot.max_gripper_opening_m)
    joint_action=torch.cat([targets[:,scene.robot.arm_joint_indices],total_opening[:,None]],dim=1)
    obs,_,_,_,info=low.step(joint_action,physics_observer=observer,native_commands=(targets,ff,limits))
    np.testing.assert_array_equal(scene.robot.articulation.data.joint_pos_target.cpu().numpy(),targets.cpu().numpy())
   phases['step_s']+=time.perf_counter()-t
   if tick%30==0:
    report.update(ticks=tick+1,total_ticks=len(replay_commands),wall_s=time.perf_counter()-start,simulation_s=float(obs['episode_time_s'][0]));save(out/'status.json',report)
  wall=time.perf_counter()-start;indices=sorted(samples);observed_tcp=np.stack([samples[i]['tcp'] for i in indices]);observed_peg=np.stack([samples[i]['peg'] for i in indices])
  def summarize_geometry(poses):
   top=hole+np.array([0.,0.,cfg.WORKPIECE_HEIGHT_M]);metrics=[peg_geometry(x[:3],Rotation.from_quat(x[3:]).apply([0.,0.,1.]),top,scene.hole_radius_m,low.peg_diameter) for x in poses]
   return {'max_depth_m':max(m['depth'] for m in metrics),'final_depth_m':metrics[-1]['depth'],'final_tilt_deg':metrics[-1]['tilt_deg'],'max_tilt_deg':max(m['tilt_deg'] for m in metrics),'final_inside':bool(metrics[-1]['geometry_inside']),'final_axis_error_m':metrics[-1]['axis_xy_error']}
  def slip(ee,pe):
   lifted=np.flatnonzero(pe[:,2]>=cfg.MIN_LIFTED_PEG_CENTER_Z_M)
   if not len(lifted):return {'lifted':False,'max_relative_translation_m':None,'max_relative_rotation_deg':None}
   relative=Rotation.from_quat(ee[:,3:]).inv().apply(pe[:,:3]-ee[:,:3]);rot=Rotation.from_quat(ee[:,3:]).inv()*Rotation.from_quat(pe[:,3:]);ref=int(lifted[0])
   return {'lifted':True,'reference':'first recorded boundary at lifted-height threshold','max_relative_translation_m':float(np.max(np.linalg.norm(relative[ref:]-relative[ref],axis=1))),'max_relative_rotation_deg':float(np.max((rot[ref:].inv()*rot[ref]).magnitude())*180/np.pi)}
  reference_geometry=summarize_geometry(peg);replay_geometry=summarize_geometry(observed_peg)
  report.update(state='completed',replay_success=bool(low.success[0]),reason=low.reasons[0],wall_s=wall,simulation_s=float(times[-1]-times[0]),realtime_factor=float(times[-1]-times[0])/wall,phases=phases,matched_boundaries=len(indices),expected_boundaries=len(times),initial_tcp_error_m=float(np.linalg.norm(observed_tcp[0,:3]-tcp[0,:3])),max_tcp_error_m=float(np.max(np.linalg.norm(observed_tcp[:,:3]-tcp[indices,:3],axis=1))),max_peg_error_m=float(np.max(np.linalg.norm(observed_peg[:,:3]-peg[indices,:3],axis=1))),reference_geometry=reference_geometry,replay_geometry=replay_geometry,reference_slip=slip(tcp,peg),replay_slip=slip(observed_tcp,observed_peg),max_radial_violation_m=float(low.max_radial_violation[0]),max_bottom_penetration_m=float(low.max_bottom_penetration[0]),physics_hz=round(1/low.physics_dt),servo_hz=round(1/low.control_period),position_iterations=cfg.SCENE_MIN_POSITION_ITERATIONS,finished_unix_s=time.time())
  report['compatibility_probe_passed']=bool(report['replay_success'] and report['matched_boundaries']==report['expected_boundaries'] and replay_geometry['final_inside'] and replay_geometry['final_depth_m']>=cfg.INSERTION_SUCCESS_DEPTH_M)
  np.savez_compressed(out/'observed_trace.npz',indices=np.array(indices),tcp=observed_tcp,peg=observed_peg)
  save(out/'status.json',report);print(json.dumps(report,indent=2),flush=True)
 except BaseException as error:
  report.update(state='error',error=str(error),traceback=traceback.format_exc());save(out/'status.json',report);raise
 finally:
  from env_yam import close_simulation
  close_simulation(launcher.app)
if __name__=='__main__':main()
