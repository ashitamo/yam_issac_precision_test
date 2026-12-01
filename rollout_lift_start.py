"""Prepare a physically grasped peg with the existing expert, without resetting physics."""
import time
from collections import deque
import numpy as np
import torch

def prepare_expert_lift(env, cameras, output_dir, horizon, clearance_mm, timeout_s=12.):
    from env_expert import ParallelExpert
    low=env.env
    previous=(low.include_diagnostics,low.lean_step,env.capture_servo_trace)
    low.include_diagnostics=True
    low.lean_step=False
    env.capture_servo_trace=False
    obs=low.get_observations()
    expert=ParallelExpert(low.scene,output_dir,clearance_mm,observation=obs)
    ready=np.zeros(low.num_envs,dtype=bool)
    history=deque(maxlen=horizon)
    started=time.perf_counter()
    def observe(dt,current):
        expert.observe(dt,current)
        for i,controller in enumerate(expert.experts):
            if not ready[i] and controller.finished:
                raise RuntimeError(f'Expert preparation failed in row {i}')
            if controller.stage_index>=4:
                ready[i]=True
                controller.finished=True # Freeze completed lift target; never issue transfer.
    try:
        for _ in range(int(timeout_s/env.period)):
            action=expert.get_cartesian_actions(env.period,observation=obs)
            obs,_,terminated,truncated,_=env.step(action,physics_observer=observe)
            frames=cameras.capture(low.scene.sim,low.global_steps*low.physics_dt)
            history.append((np.stack([np.moveaxis(f['rgb'],-1,0) for f in frames]).copy(),obs))
            if bool((terminated|truncated).any()):raise RuntimeError('Environment terminated during expert lift')
            if ready.all():break
        if not ready.all():raise RuntimeError('Expert lift preparation timeout')
        if not bool((obs['privileged']['peg_pose_base'][:,2]>=__import__('env_config').MIN_LIFTED_PEG_CENTER_Z_M).all()):
            raise RuntimeError('Peg did not remain lifted at handoff')
        preparation_s=obs['episode_time_s'].cpu().tolist()
        # Reset only task clocks; preserve joints, peg, velocities, contacts and IK state.
        low.episode_steps.zero_()
        obs=low.get_observations()
        env.boundary_observation=obs
        return obs,list(history),dict(mode='expert_lift',preparation_simulation_s=preparation_s,preparation_wall_s=time.perf_counter()-started,
            handoff_tcp_pose=obs['ee_pose_base'].cpu().tolist(),handoff_peg_pose=obs['privileged']['peg_pose_base'].cpu().tolist(),
            physical_reset_at_handoff=False,history='actual expert final policy-rate observations',policy_timeout_s=low.max_episode_seconds)
    finally:
        low.include_diagnostics,low.lean_step,env.capture_servo_trace=previous
