"""Explicit held-peg initial condition and post-lift expert for bounded experiments."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import env_config as cfg
from env_task import peg_geometry
from env_expert import GraspValidation,ParallelExpert

CENTER_START_TCP_Z_M=.16

def configure_center_camera():
    # Fixed mount for every hole; no oracle camera aiming.
    cfg.GRASPED_CENTER_START=True
    cfg.CAMERA_POSITION_M=(0.,.13,.077006)
    angle=np.deg2rad(34.)
    cfg.CAMERA_QUAT_XYZW=(0.,float(np.sin(angle/2)),-float(np.cos(angle/2)),0.)

def initialize_grasped(env,clearance_mm,settle_s=.3,*,start_profile='recorded_lift'):
    if start_profile not in ('recorded_lift','grid_center'):raise ValueError('Unknown held start profile')
    """Place one recorded, physically feasible grasp in each clone; no grasp trajectory."""
    import h5py
    root=Path(__file__).resolve().parent
    selected=json.loads((root/'outputs/replay_repair_20261116_001/coverage_manifest.json').read_text())['datasets'][f'{clearance_mm:.2f}']['r08_c08']
    source=Path(selected['file'])
    with h5py.File(source) as f:
        meta=json.loads(f.attrs['metadata_json'])
        result=source.parent.parent/'expert_diagnostics'/f"batch_{meta['batch_id']:03d}"/f"env_{meta['env_id']:03d}"/'pick_insert_result.json'
        stages=json.loads(result.read_text())['stages'];cut=sum(x['duration_s'] for x in stages[:next(i for i,x in enumerate(stages) if x['stage']=='lift')+1])
        index=int(np.searchsorted(f['time/episode_s'][:],cut))
        arm=f['obs/joint_position'][index];opening=float(f['obs/gripper_opening'][index,0]);peg=f['privileged/peg_pose_base'][index]
        recorded_tcp=f['obs/ee_pose_base'][index]
    fixed_target=None
    if start_profile=='grid_center':
        from env_workspace_grid import YamKinematics
        model=YamKinematics(cfg.PROJECT_ROOT/'assets/yam_robot_with_gripper/config/cumotion/yam.urdf')
        fixed_target=np.array([*cfg.GRID_CENTER_XY_M,CENTER_START_TCP_Z_M])
        orientation=Rotation.from_euler('z',cfg.GRASP_YAW_DEG,degrees=True)*Rotation.from_euler('x',180,degrees=True)
        solution=model.solve(fixed_target,orientation,np.asarray(arm))
        if not solution['reachable']:raise RuntimeError('Central held start is not reachable')
        position,rotation=model.fk(solution['q'])
        original_rotation=Rotation.from_quat(recorded_tcp[3:])
        relative_position=original_rotation.inv().apply(peg[:3]-recorded_tcp[:3])
        relative_rotation=original_rotation.inv()*Rotation.from_quat(peg[3:])
        peg=np.r_[position+rotation.apply(relative_position),(rotation*relative_rotation).as_quat()]
        arm=np.asarray(solution['q'])
    low=env.env;art=low.robot.articulation;device=low.device
    q=art.data.joint_pos.clone();q[:,low.robot.arm_joint_indices]=torch.as_tensor(arm,device=device,dtype=q.dtype)
    q[:,low.robot.gripper_joint_indices]=low.robot.opening_to_joint_position(opening)
    art.write_joint_state_to_sim(position=q,velocity=torch.zeros_like(q));art.set_joint_position_target(target=q)
    pose=torch.as_tensor(np.tile(peg,(low.num_envs,1)),device=device,dtype=torch.float32)
    pose[:,:3]+=low.scene.scene.env_origins
    # Recorded public quaternion is XYZW; Isaac native root pose is WXYZ.
    native=torch.cat([pose[:,:3],pose[:,6:7],pose[:,3:6]],dim=1)
    low.scene.peg.write_root_pose_to_sim(root_pose=native)
    low.scene.peg.write_root_velocity_to_sim(root_velocity=torch.zeros((low.num_envs,6),device=device))
    low.scene.sim.forward();obs=low.get_observations();env.boundary_observation=obs
    env.last_joint_target=obs['joint_position'].clone();env.controller.reset()
    action=torch.cat([obs['ee_pose_base'],torch.full((low.num_envs,1),(cfg.HOLE_DIAMETER_MM-2*clearance_mm-cfg.GRASP_PRELOAD_MM)/1000,device=device)],dim=1)
    initial_tcp=obs['ee_pose_base'].cpu().numpy();initial_peg=obs['privileged']['peg_pose_base'].cpu().numpy()
    def relative(tcp,p):return Rotation.from_quat(tcp[:,3:]).inv().apply(p[:,:3]-tcp[:,:3])
    before=relative(initial_tcp,initial_peg)
    for _ in range(round(settle_s/env.period)):
        obs,_,terminated,truncated,_=env.step(action)
        if bool((terminated|truncated).any()):raise RuntimeError('Held-peg initialization terminated')
    after=relative(obs['ee_pose_base'].cpu().numpy(),obs['privileged']['peg_pose_base'].cpu().numpy())
    slip=np.linalg.norm(after-before,axis=1)
    if np.any(slip>.001) or not bool((obs['privileged']['peg_pose_base'][:,2]>=cfg.MIN_LIFTED_PEG_CENTER_Z_M).all()):
        raise RuntimeError(f'Invalid initialized grasp, slip={slip.tolist()}')
    low.episode_steps.zero_();obs=low.get_observations();env.boundary_observation=obs
    return obs,dict(mode='grid_center_grasp_initialized' if start_profile=='grid_center' else 'recorded_lift_grasp_initialized',fixed_tcp_target_base_m=None if fixed_target is None else fixed_target.tolist(),source=str(source),source_frame=index,settle_s=settle_s,slip_m=slip.tolist(),welded=False)

class GraspedExpert(GraspValidation):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        position,orientation=self._ee_pose();peg=self._peg_position();axis=self._peg_axis()
        geometry=peg_geometry(peg,axis,self.hole_top,self.hole_radius_m,self.peg_diameter)
        self.orientation=orientation
        self.hold_reference=orientation.inv().apply(peg-position)
        self.tip_in_ee=orientation.inv().apply(geometry['tip']-position)
        opening=self.peg_diameter-self.preload_mm/1000
        self.transfer_start_position=position.copy()
        transfer_tip_z=geometry['tip'][2]
        if getattr(cfg,'GRASPED_CENTER_START',False):
            # Descend continuously while translating; high outer poses are unreachable.
            transfer_tip_z-=max(0.,position[2]-cfg.GRASP_APPROACH_Z_M)
        tip_goal=np.r_[self.hole_top[:2],transfer_tip_z]
        self.transfer_goal_position=tip_goal-self.orientation.apply(self.tip_in_ee)
        self.transfer_duration_s=self._cartesian_duration(np.linalg.norm(self.transfer_goal_position-position),cfg.TRANSFER_SPEED_M_S,cfg.TRANSFER_ACCELERATION_M_S2)
        self.align_goal_position=self.hole_top+np.array([0,0,cfg.PREINSERT_TIP_GAP_M])-self.orientation.apply(self.tip_in_ee)
        self.stages=[('transfer',position.copy(),opening),('align',self.align_goal_position.copy(),opening),('insert',self.align_goal_position.copy(),opening),('release',self.align_goal_position.copy(),cfg.GRASP_OPENING_M)]
        if getattr(cfg,'GRASPED_DIRECT_APPROACH',False):
            # One trajectory to the pre-insertion pose; no140mm waypoint or transfer gate.
            self.align_start_position=position.copy()
            self.align_approach_duration_s=self._cartesian_duration(
                np.linalg.norm(self.align_goal_position-position),
                cfg.TRANSFER_SPEED_M_S,cfg.TRANSFER_ACCELERATION_M_S2)
            self.stages=[('align',position.copy(),opening),
                         ('insert',self.align_goal_position.copy(),opening),
                         ('release',self.align_goal_position.copy(),cfg.GRASP_OPENING_M)]
        self.stage_index=0;self.stage_time=0.;self.grasp_success=True
        self.target_q=self.commanded_q.copy();self.last_transfer_ik_time=-1.
        print('[EXPERT] Held start: continuous transfer -> align -> insert -> release',flush=True)

class GraspedParallelExpert(ParallelExpert):
    def _new_expert(self,env_id):
        folder=self.output_dir/f'env_{env_id:03d}'
        if self.episode_ids[env_id]:folder/=f'episode_{self.episode_ids[env_id]:03d}'
        return GraspedExpert(self.scene.robot,self.scene.peg,self.clearance_mm,hole_radius_m=self.scene.hole_radius_m,env_id=env_id,env_origin=self.origins[env_id],workpiece_position=self.scene.workpiece_positions[env_id],output_dir=folder,defer_commands=True,observation=self.observation)
