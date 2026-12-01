"""Render fixed central held start and audit all289 candidate hole sight lines."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 from isaaclab.app import AppLauncher
 p=argparse.ArgumentParser();AppLauncher.add_app_launcher_args(p)
 p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--mount_y',type=float,default=.13);p.add_argument('--tilt_deg',type=float,default=30.)
 a=p.parse_args();a.enable_cameras=True;a.device='cuda:0';app=AppLauncher(a).app
 try:
  import numpy as np,torch,cv2
  from scipy.spatial.transform import Rotation
  import env_config as cfg
  from env_yam import create_simulation,ParallelYamScene,YamPickInsertEnv,CartesianYamEnv,close_simulation
  from env_dataset import WristCameraBatch
  from env_workspace_grid import get_grid_point
  from expert_grasped_start import initialize_grasped
  import isaaclab.sim as sim_utils
  from omni.physx import get_physx_scene_query_interface
  for k,v in cfg.EXPERT_FAST_OVERRIDES.items():setattr(cfg,k,v)
  cfg.SCENE_MIN_POSITION_ITERATIONS=16;cfg.PEG_POSITION_ITERATIONS=16
  cfg.CAMERA_POSITION_M=(0.,a.mount_y,.077006);angle=np.deg2rad(a.tilt_deg);cfg.CAMERA_QUAT_XYZW=(0.,np.sin(angle/2),-np.cos(angle/2),0.)
  sim=create_simulation('cpu');light=sim_utils.DomeLightCfg(intensity=cfg.LIGHT_INTENSITY);light.func('/World/Light',light)
  scene=ParallelYamScene(sim,1,.5,[get_grid_point('r08_c08')['hole_position_m']]);cameras=WristCameraBatch([path+'/YAM/Geometry/world/base' for path in scene.scene.env_prim_paths]);sim.reset()
  low=YamPickInsertEnv(scene,.5,control_period_s=1/240,max_episode_seconds=32);env=CartesianYamEnv(low);env.reset();obs,initialization=initialize_grasped(env,.5,start_profile='grid_center')
  for _ in range(8):frames=cameras.capture(sim,low.global_steps*low.physics_dt,force=True)
  camera=cameras.camera.camera;K=camera.data.intrinsic_matrices[0].cpu().numpy();position=camera.data.pos_w[0].cpu().numpy();q=camera.data.quat_w_ros[0].cpu().numpy();rot=Rotation.from_quat(q[[1,2,3,0]])
  origin=scene.scene.env_origins[0].cpu().numpy();query=get_physx_scene_query_interface();rows=[];image=frames[0]['rgb'].copy()
  for i in range(17):
   for j in range(17):
    grid=f'r{i:02d}_c{j:02d}';hole=np.array(get_grid_point(grid)['hole_position_m'])+origin+[0,0,cfg.WORKPIECE_HEIGHT_M+.00005];v=rot.inv().apply(hole-position);uv=(K@v)[:2]/v[2];margin=float(min(uv[0],640-uv[0],uv[1],360-uv[1]));delta=hole-position;distance=np.linalg.norm(delta)
    hit=query.raycast_closest(tuple(position),tuple(delta/distance),float(distance-.0005));occluded=bool(hit.get('hit',False));inside=bool(v[2]>0 and margin>10)
    row=dict(grid_id=grid,pixel=uv.tolist(),margin_px=margin,in_frame=inside,occluded=occluded,occluder=str(hit.get('collision','')) if occluded else None,visible_center=inside and not occluded)
    rows.append(row)
    if inside:cv2.circle(image,tuple(np.round(uv).astype(int)),2,(0,255,0) if not occluded else (255,0,0),-1)
  a.output_dir.mkdir(parents=True,exist_ok=False)
  from PIL import Image
  Image.fromarray(frames[0]['rgb']).save(a.output_dir/'initial_rgb.png');Image.fromarray(image).save(a.output_dir/'candidate_grid_projection.png')
  report=dict(scope='One actual central workpiece render; all289 hypothetical grid hole-mouth center rays checked against real robot/peg geometry. Projection is not a render of289 simultaneous holes.',mount_y=a.mount_y,tilt_deg=a.tilt_deg,initialization=initialization,initial_tcp=obs['ee_pose_base'].cpu().tolist(),in_frame=sum(r['in_frame'] for r in rows),visible_centers=sum(r['visible_center'] for r in rows),occluded=sum(r['occluded'] for r in rows),minimum_margin_px=min(r['margin_px'] for r in rows),rows=rows)
  (a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('rows','initialization')}),flush=True)
 except BaseException as error:
  import traceback
  traceback.print_exc()
  a.output_dir.parent.mkdir(parents=True,exist_ok=True)
  a.output_dir.with_suffix('.error.json').write_text(json.dumps(dict(error=repr(error),traceback=traceback.format_exc()),indent=2))
  raise
 finally:
  from env_yam import close_simulation
  close_simulation(app)
if __name__=='__main__':main()
