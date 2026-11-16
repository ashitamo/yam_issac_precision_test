"""One expert, unchanged physics/control, optional camera and CPU profile; no dataset writes."""
import argparse,hashlib,json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def main():
 from isaaclab.app import AppLauncher
 p=argparse.ArgumentParser(description=__doc__);AppLauncher.add_app_launcher_args(p)
 p.add_argument('--source_root',type=Path,default=ROOT);p.add_argument('--output_dir',type=Path,required=True)
 p.add_argument('--grid_id',default='r08_c08');p.add_argument('--clearance_mm',type=float,default=.5)
 p.add_argument('--cameras',action='store_true');p.add_argument('--profile',action='store_true')
 p.add_argument('--no_runtime_queries',action='store_true')
 p.add_argument('--max_sim_seconds',type=float,default=60)
 p.add_argument('--runtime_profile',choices=['reference_gpu192','fast_cpu16','fast_cpu32'])
 p.add_argument('--solver_iterations',type=int,choices=[4,8,16,32,64,96,128,192])
 args=p.parse_args()
 from simulation_runtime import resolve_runtime
 args.device,args.solver_iterations=resolve_runtime(args.runtime_profile,args.device,args.solver_iterations)
 sys.path.insert(0,str(args.source_root.resolve()));out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
 args.enable_cameras=args.cameras;launcher=AppLauncher(args)
 try:
  import numpy as np,torch
  import env_config as cfg
  from env_workspace_grid import get_grid_point,grid_center_initial_configuration
  from env_yam import create_simulation,ParallelYamScene,YamPickInsertEnv,CartesianYamEnv
  from env_expert import ParallelExpert
  from env_profiling import RolloutProfiler
  from contextlib import nullcontext
  from isaaclab import sim as sim_utils
  np.random.seed(0);torch.manual_seed(0)
  for key,value in cfg.EXPERT_FAST_OVERRIDES.items():setattr(cfg,key,value)
  if args.solver_iterations is not None:
   cfg.SCENE_MIN_POSITION_ITERATIONS=args.solver_iterations;cfg.PEG_POSITION_ITERATIONS=args.solver_iterations
  cfg.INITIAL_POSE_PROFILE='grid_center';cfg.INITIAL_ARM_JOINT_POSITIONS=tuple(grid_center_initial_configuration()['q'])
  sim=create_simulation(args.device)
  import carb
  print('PHYSICS_EXECUTION_SETTINGS', {key:carb.settings.get_settings().get(key) for key in ('/persistent/physics/numThreads','/physics/physxDispatcher','/physics/updateToUsd','/physics/updateVelocitiesToUsd')},flush=True)
  light=sim_utils.DomeLightCfg(intensity=cfg.LIGHT_INTENSITY);light.func('/World/Light',light)
  scene=ParallelYamScene(sim,1,args.clearance_mm,[get_grid_point(args.grid_id)['hole_position_m']])
  camera=None
  if args.cameras:
   from env_dataset import WristCameraBatch
   camera=WristCameraBatch([path+'/YAM/Geometry/world/base' for path in scene.scene.env_prim_paths])
  sim.reset();checks=scene.validate_workpiece_colliders()
  if not all(x['passed'] for x in checks):raise RuntimeError('Collider check failed')
  if args.no_runtime_queries:sim.get_physics_context().set_enable_scene_query_support(False)
  low=YamPickInsertEnv(scene,args.clearance_mm,max_episode_seconds=args.max_sim_seconds)
  if hasattr(low,'cache_cpu_observations'):low.cache_cpu_observations=True
  env=CartesianYamEnv(low)
  if args.runtime_profile and args.runtime_profile.startswith('fast_cpu'):
   low.include_diagnostics=False;low.lean_step=True;env.capture_servo_trace=False
  obs,_=env.reset(reset_mode='simulation')
  if camera:
   for _ in range(8):camera.capture(sim,low.global_steps*low.physics_dt,force=True)
  expert=ParallelExpert(scene,out/'expert',args.clearance_mm,observation=obs)
  profiler=RolloutProfiler();low.profile_seconds={};phases={};trace=[];frames=[]
  def charge(name,start):phases[name]=phases.get(name,0)+time.perf_counter()-start
  original=sim.step
  def step(*a,**kw):
   start=time.perf_counter()
   try:return original(*a,**kw)
   finally:charge('engine_step',start)
  sim.step=step
  start=time.perf_counter();ticks=0
  with profiler.rollout() if args.profile else nullcontext():
   while ticks<round(args.max_sim_seconds/env.period)+1:
    t=time.perf_counter();action=expert.get_cartesian_actions(env.period,observation=obs);charge('expert_command',t)
    def observer(dt,current):
     expert.observe(dt,getattr(low,'host_observation',None) or current)
     if expert.experts[0].finished and not expert.experts[0].insertion_success:low.report_failure([0],'expert_controller_failed')
    t=time.perf_counter();obs,_,term,trunc,info=env.step(action,physics_observer=observer);charge('env_step',t)
    if camera:
     t=time.perf_counter();frame=camera.capture(sim,low.global_steps*low.physics_dt)[0];charge('camera',t)
     frames.append(hashlib.sha256(frame['rgb'].tobytes()+frame['depth'].tobytes()).hexdigest())
    trace.append(np.r_[action.cpu().numpy()[0],obs['ee_pose_base'].cpu().numpy()[0],obs['joint_position'].cpu().numpy()[0],obs['privileged']['peg_pose_base'].cpu().numpy()[0]])
    ticks+=1
    if ticks%30==0:
     (out/'progress.json').write_text(json.dumps({'ticks':ticks,'simulation_s':float(obs['episode_time_s'][0]),'wall_s':time.perf_counter()-start,'phases':phases}))
    if bool(term[0] or trunc[0]):break
  elapsed=time.perf_counter()-start;simulation=float(obs['episode_time_s'][0]);np.savez_compressed(out/'trace.npz',trace=np.stack(trace))
  report={'state':'completed','success':bool(low.success[0]),'reason':low.reasons[0],'grid_id':args.grid_id,'clearance_mm':args.clearance_mm,'ticks':ticks,'simulation_s':simulation,'wall_s':elapsed,'realtime_factor':simulation/elapsed,'phases':phases,'low_level':low.profile_seconds,'camera':args.cameras,'profile':args.profile,'source_sha256':{name:hashlib.sha256((args.source_root/name).read_bytes()).hexdigest() for name in ('env_yam.py','env_task.py','env_config.py','robot_yam.py','env_expert.py','env_dataset.py')},'physics_dt':low.physics_dt,'servo_dt':low.control_period,'solver_position_iterations':cfg.SCENE_MIN_POSITION_ITERATIONS,'frame_hashes':frames}
  (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
  if args.profile:profiler.save(out/'profile')
  print(json.dumps({k:v for k,v in report.items() if k not in ('frame_hashes','source_sha256')}),flush=True)
 finally:
  from env_yam import close_simulation
  close_simulation(launcher.app)
if __name__=='__main__':main()
