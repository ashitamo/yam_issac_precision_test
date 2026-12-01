"""Fresh-process RGB/state closed-loop evaluation; never uses expert actions."""
import argparse,hashlib,json,time,traceback
from pathlib import Path

def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__);AppLauncher.add_app_launcher_args(p)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output_dir',type=Path,required=True)
    p.add_argument('--grid_ids',nargs='+',required=True);p.add_argument('--execution_horizon',type=int,default=8)
    p.add_argument('--max_episode_seconds',type=float,default=32.)
    p.add_argument('--scope',default='development_32')
    p.add_argument('--start_mode',choices=['standard','expert_lift','grasped_center'],default='standard')
    p.add_argument('--runtime_profile',choices=['reference_gpu192','fast_cpu16','fast_cpu32'],default='fast_cpu16')
    p.add_argument('--solver_iterations',type=int,choices=[4,8,16,32,64,96,128,192])
    p.add_argument('--diagnostic_reference',type=Path)
    p.add_argument('--diagnostic_seconds',type=float,default=None)
    p.add_argument('--record_video',action='store_true')
    p.add_argument('--video_grid_ids',nargs='+')
    p.add_argument('--video_dir',type=Path)
    p.add_argument('--policy_device',default=None,help='Inference device; defaults to simulation --device')
    p.add_argument('--render_device',default=None,help='Optional renderer CUDA device, independent of CPU physics')
    args=p.parse_args()
    if args.video_grid_ids is not None and (len(set(args.video_grid_ids))!=len(args.video_grid_ids) or not set(args.video_grid_ids)<=set(args.grid_ids)):p.error('Invalid video grid subset')
    from simulation_runtime import resolve_runtime
    requested_device=args.device
    args.device,args.solver_iterations=resolve_runtime(args.runtime_profile,args.device,args.solver_iterations)
    if args.runtime_profile and args.device=='cpu':
        graphics_device=requested_device if str(requested_device).startswith('cuda:') else 'cuda:0'
        args.policy_device=args.policy_device or graphics_device;args.render_device=args.render_device or graphics_device
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    if args.execution_horizon<1 or args.max_episode_seconds<=0:p.error('Invalid horizons')
    if args.scope=='cpu_backend_probe' and not 1<=len(args.grid_ids)<=4:p.error('CPU compatibility probes are limited to1–4 positions')
    args.enable_cameras=True
    report=dict(state='starting',checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        grid_ids=args.grid_ids,execution_horizon=args.execution_horizon,timeout_s=args.max_episode_seconds,
        scope=args.scope,runtime_profile=args.runtime_profile,rows=[],started_unix_s=time.time())
    save(out/'status.json',report)
    simulation_device=args.device
    if args.render_device:args.device=args.render_device
    launcher=AppLauncher(args);args.device=simulation_device
    video=None;contacts=None
    try:
        import numpy as np
        import torch
        import env_config as cfg
        from policies.inference import PolicyInference
        from grid_splits import load_manifest,digest
        from env_workspace_grid import get_grid_point
        from env_yam import create_simulation,ParallelYamScene,YamPickInsertEnv,CartesianYamEnv
        from env_dataset import WristCameraBatch
        from rollout_metrics import RolloutMetrics,summarize
        from collections import deque
        from isaaclab import sim as sim_utils
        model=PolicyInference(args.checkpoint,device=args.policy_device or args.device,seed=0);metadata=model.checkpoint['collection_metadata']
        for key,value in metadata['environment_config'].items():
            if isinstance(value,(int,float,bool)) or value is None:setattr(cfg,key,value)
            elif isinstance(value,list) and all(isinstance(x,(int,float)) for x in value):setattr(cfg,key,tuple(value))
        if args.solver_iterations is not None:
            cfg.SCENE_MIN_POSITION_ITERATIONS=args.solver_iterations;cfg.PEG_POSITION_ITERATIONS=args.solver_iterations
        # Explicit training-era initial condition; expert warning policy is unused.
        joints=metadata['robot_config'].get('initial_joint_positions',{})
        cfg.INITIAL_ARM_JOINT_POSITIONS=tuple(joints[f'joint{i}'] for i in range(1,7)) if joints else None
        cfg.INITIAL_POSE_PROFILE=metadata['environment_config'].get('INITIAL_POSE_PROFILE','recorded_checkpoint')
        np.random.seed(metadata['seed']);torch.manual_seed(metadata['seed'])
        split=load_manifest();report['split_manifest_sha256']=digest(split)
        positions=[get_grid_point(g)['hole_position_m'] for g in args.grid_ids]
        sim=create_simulation(args.device);light=sim_utils.DomeLightCfg(intensity=cfg.LIGHT_INTENSITY);light.func('/World/Light',light)
        scene=ParallelYamScene(sim,len(positions),metadata['clearance_mm'],positions)
        cameras=WristCameraBatch([path+'/YAM/Geometry/world/base' for path in scene.scene.env_prim_paths])
        from rollout_contact import PegWorkpieceContacts
        contacts=PegWorkpieceContacts(scene)
        overview=None
        if args.record_video or args.video_dir:
            from rollout_video import OverviewCamera,RolloutVideoRecorder
            overview=OverviewCamera(scene)
        sim.reset()
        checks=scene.validate_workpiece_colliders()
        if not all(c['passed'] for c in checks):raise RuntimeError('Collider validation failed')
        low=YamPickInsertEnv(scene,metadata['clearance_mm'],control_period_s=1/round(1/metadata['servo_period_s']),max_episode_seconds=args.max_episode_seconds)
        low.policy_success_hold_s=1.0
        low.policy_radial_tolerance_m=.00002
        report['success_definition']=dict(version='policy_dual_hole_bottom_hold_v2',radial_tolerance_m=low.policy_radial_tolerance_m,strict_radial_tolerance_m=0.,termination='strict success or time limit; relaxed success latched independently',hold_s=1.0,bottom_tolerance_m=cfg.RELEASE_BOTTOM_TOLERANCE_M,require_hole_geometry=True,require_open_gripper=False,require_speed_limit=False,require_prior_lift=False)
        env=CartesianYamEnv(low)
        if args.runtime_profile and args.runtime_profile.startswith('fast_cpu'):
            low.include_diagnostics=False;low.lean_step=True;env.capture_servo_trace=False
        obs,_=env.reset(reset_mode='simulation')
        if args.start_mode=='grasped_center':
            from expert_grasped_start import initialize_grasped
            if metadata.get('expert_profile') not in ('grasped_center_v2','grasped_center_fast_v3','grasped_direct_v4'):raise ValueError('Central held-start requires matching collection profile')
            obs,report['start_condition']=initialize_grasped(env,metadata['clearance_mm'],start_profile='grid_center')
            cameras.reset()
        contacts.touched[:]=False
        if overview is not None:overview.initialize_view()
        for _ in range(8):
            cameras.capture(sim,low.global_steps*low.physics_dt,force=True)
            if overview is not None:overview.capture(low.global_steps*low.physics_dt)
        if overview is not None:
            video=RolloutVideoRecorder(args.video_dir or out/'videos',args.grid_ids,args.execution_horizon,algorithm=model.config['model']['algorithm'],record_grid_ids=args.video_grid_ids)
        reference=None
        if args.diagnostic_reference:
            report['initial_policy_state_pose8']=torch.cat([obs['ee_pose_base'],obs['gripper_opening']],dim=1).cpu().tolist()
            import h5py
            from PIL import Image
            with h5py.File(args.diagnostic_reference,'r') as f:
                reference=dict(tcp=f['obs/ee_pose_base'][:],actions=f['actions/tcp_pose_absolute'][:],rgb0=f['obs/images/rgb'][0])
            for _ in range(8):cameras.capture(sim,low.global_steps*low.physics_dt,force=True)
        horizon=model.config['model']['observation_horizon'];history=deque(maxlen=horizon)
        lift_history=[]
        if args.start_mode=='expert_lift':
            from rollout_lift_start import prepare_expert_lift
            obs,lift_history,report['start_condition']=prepare_expert_lift(env,cameras,out/'expert_preparation',horizon,metadata['clearance_mm'])
            contacts.touched[:]=False
        elif args.start_mode!='grasped_center':report['start_condition']={'mode':'standard'}
        rows=[]
        for grid,pos in zip(args.grid_ids,positions):
            top=np.array(pos);top[2]+=cfg.WORKPIECE_HEIGHT_M
            rows.append(RolloutMetrics(grid,'train' if grid in split['groups']['train'] else 'val',top,scene.hole_radius_m,low.peg_diameter))
            rows[-1].row['success_definition']=report['success_definition']
            rows[-1].row.update(strict_success=None,strict_success_time_s=None,success_time_s=None)
            rows[-1].row['progress_definition']='0:none,0.33:lift,0.66:PhysX peg-workpiece contact,1:hole bottom hold1s'
        done=np.zeros(len(rows),dtype=bool);chunk=None;index=0
        report.update(state='running',algorithm=model.config['model']['algorithm'],device=args.device,policy_device=str(model.device),render_device=args.render_device or args.device,
            initial_pose=cfg.INITIAL_POSE_PROFILE,initial_joint_positions=cfg.INITIAL_ARM_JOINT_POSITIONS,
            solver_position_iterations=cfg.SCENE_MIN_POSITION_ITERATIONS,recorded_solver_position_iterations=metadata['environment_config'].get('SCENE_MIN_POSITION_ITERATIONS'),
            runtime_profile_sha256=hashlib.sha256((cfg.PROJECT_ROOT/'simulation_runtime.py').read_bytes()).hexdigest(),physics_hz=round(1/low.physics_dt),servo_hz=round(1/metadata['servo_period_s']),
            evaluation_source_sha256={name:hashlib.sha256((cfg.PROJECT_ROOT/name).read_bytes()).hexdigest() for name in metadata['source_sha256']},
            training_source_sha256=metadata['source_sha256'],source_match=False)
        report['source_match']=report['evaluation_source_sha256']==report['training_source_sha256']
        def read_policy_state(observation):
            representation=model.config['model'].get('state_representation')
            if representation=='tcp_hole_peg_truth_v4':
                from state_repr_v4 import encode_state22
                tcp=torch.cat([observation['ee_pose_base'],observation['gripper_opening']],dim=1).cpu().numpy()
                hole=low._hole_position_base.cpu().numpy().copy();hole[:,2]+=cfg.WORKPIECE_HEIGHT_M
                peg=observation['privileged']['peg_pose_base'].cpu().numpy()
                return torch.from_numpy(encode_state22(tcp,hole,peg))
            if representation=='tcp_rotation6d_opening':
                from pose_repr import pose8_to_10
                return torch.from_numpy(pose8_to_10(torch.cat([observation['ee_pose_base'],observation['gripper_opening']],dim=1).cpu().numpy()))
            return torch.cat([observation['joint_position'],observation['gripper_opening']],dim=1).cpu()
        for rgb,previous_obs in lift_history[:-1]:
            history.append((torch.from_numpy(rgb).float()/255.,read_policy_state(previous_obs)))
        report['policy_information']=model.config['model'].get('state_representation')
        report['privileged_policy_input']=model.config['model'].get('state_representation')=='tcp_hole_peg_truth_v4'
        if reference is not None:report['initial_policy_state']=read_policy_state(obs).numpy().tolist()
        phase_seconds={};inference_calls=0;loop_start=time.perf_counter()
        def charge(name,start):phase_seconds[name]=phase_seconds.get(name,0.)+time.perf_counter()-start
        # Physical/config compatibility is explicit; current producer revision is never mislabeled as old source.
        for tick in range(int(args.max_episode_seconds*30)+2):
            if (out/'STOP_REQUESTED').exists():raise InterruptedError('Rollout stop requested')
            stamp=time.perf_counter();frames=cameras.capture(sim,low.global_steps*low.physics_dt);charge('camera',stamp)
            stamp=time.perf_counter()
            rgb=np.stack([np.moveaxis(f['rgb'],-1,0) for f in frames]).copy()
            if reference is not None and tick==0:
                Image.fromarray(frames[0]['rgb']).save(out/'initial_render.png')
                Image.fromarray(reference['rgb0']).save(out/'initial_recorded.png')
                report['initial_rgb_mean_abs_error']=float(np.abs(frames[0]['rgb'].astype(float)-reference['rgb0']).mean())
            state=read_policy_state(obs)
            history.append((torch.from_numpy(rgb).float()/255.,state))
            while len(history)<horizon:history.appendleft(history[0])
            charge('observation_preparation',stamp)
            if chunk is None or index>=min(args.execution_horizon,chunk.shape[1]):
                observations={'rgb':torch.stack([x[0] for x in history],dim=1),'state':torch.stack([x[1] for x in history],dim=1)}
                stamp=time.perf_counter();_,chunk=model.predict(observations,allow_invalid=True);charge('policy_inference',stamp);inference_calls+=1;index=0
                invalid=~np.isfinite(chunk).all(axis=(1,2))
                for row in np.flatnonzero(invalid & ~done):
                    done[row]=True;rows[row].row.update(state='completed',task_success=False,strict_success=False,reason='invalid_policy_action')
            action=chunk[:,index].copy();index+=1
            if done.any():action[done]=torch.cat([obs['ee_pose_base'],obs['gripper_opening']],dim=1).cpu().numpy()[done]
            if video is not None:
                stamp=time.perf_counter();wide=overview.capture(low.global_steps*low.physics_dt)
                video.append(wide,np.stack([f['rgb'] for f in frames]),obs['episode_time_s'].cpu().numpy(),action[:,7],done);charge('video',stamp)
            stamp=time.perf_counter();obs,_,terminated,truncated,info=env.step(torch.from_numpy(action).to(sim.device));charge('environment',stamp)
            poses=obs['privileged']['peg_pose_base'].cpu().numpy()
            if reference is not None:
                current=torch.cat([obs['ee_pose_base'],obs['gripper_opening']],dim=1).cpu().numpy()
                from pose_repr import pose8_to_10
                normalized=model.normalizer.transform(read_policy_state(obs).numpy(),'state')
                j=min(tick,len(reference['actions'])-1)
                entry=dict(tick=tick,simulation_s=float(obs['episode_time_s'][0]),action=action[0].tolist(),tcp=current[0].tolist(),peg=poses[0].tolist(),normalized_state=normalized[0].tolist(),reference_action=reference['actions'][j].tolist(),reference_tcp=reference['tcp'][min(tick+1,len(reference['tcp'])-1)].tolist())
                with (out/'diagnostic_trace.jsonl').open('a') as stream:stream.write(json.dumps(entry)+'\n')
            if video is not None:
                trace=dict(tick=tick,simulation_s=obs['episode_time_s'].cpu().tolist(),actions=action.tolist(),tcp=obs['ee_pose_base'].cpu().tolist(),opening=obs['gripper_opening'].cpu().tolist(),peg=poses.tolist())
                with (out/'video_trace.jsonl').open('a') as stream:stream.write(json.dumps(trace)+'\n')
            for row,m in enumerate(rows):
                if done[row]:continue
                m.update(poses[row],float(obs['episode_time_s'][row]),low.max_radial_violation[row],low.max_bottom_penetration[row],workpiece_contact=bool(contacts.touched[row]))
                strict=bool(low.policy_strict_success[row]);relaxed=bool(low.policy_relaxed_success[row])
                complete=bool(terminated[row] or truncated[row])
                m.row.update(task_success=relaxed,strict_success=strict if complete or strict else None,
                    success_time_s=float(low.policy_relaxed_success_time[row]) if relaxed else None,
                    strict_success_time_s=float(low.policy_strict_success_time[row]) if strict else None)
                if relaxed:m.row['progress']=1.
                if bool(terminated[row] or truncated[row]):
                    done[row]=True;m.finish(bool(info['success'][row]),info['reason'][row])
            report.update(policy_tick=tick+1,rows=[m.row for m in rows],summary=summarize([m.row for m in rows]),phase_seconds=phase_seconds,inference_calls=inference_calls,loop_wall_s=time.perf_counter()-loop_start,updated_unix_s=time.time())
            if tick%10==0 or done.all():save(out/'status.json',report)
            if done.all():break
            if args.diagnostic_seconds is not None and float(obs['episode_time_s'][0])>=args.diagnostic_seconds:break
        for row,m in enumerate(rows):
            if not done[row]:
                m.finish(bool(low.policy_relaxed_success[row]),'diagnostic_time_limit' if args.diagnostic_seconds is not None else 'policy_timeout')
                m.row['strict_success']=True if low.policy_strict_success[row] else (None if args.diagnostic_seconds is not None else False)
        if video is not None:
            frames=cameras.capture(sim,low.global_steps*low.physics_dt);wide=overview.capture(low.global_steps*low.physics_dt)
            video.append(wide,np.stack([f['rgb'] for f in frames]),obs['episode_time_s'].cpu().numpy(),action[:,7],np.ones(len(rows),dtype=bool));video.close();report['videos']=video.metadata()
        wall=time.perf_counter()-loop_start;simulated=max(float(x) for x in obs['episode_time_s'])
        report.update(loop_wall_s=wall,simulation_s=simulated,realtime_factor=simulated/wall,phase_seconds=phase_seconds,inference_calls=inference_calls)
        report.update(state='completed',rows=[m.row for m in rows],summary=summarize([m.row for m in rows]),finished_unix_s=time.time());save(out/'status.json',report)
    except BaseException as error:
        report.update(state='stopped' if isinstance(error,InterruptedError) else 'error',error=str(error),traceback=traceback.format_exc(),updated_unix_s=time.time());save(out/'status.json',report)
        raise
    finally:
        if contacts is not None:contacts.close()
        if video is not None:video.close()
        from env_yam import close_simulation
        close_simulation(launcher.app)
if __name__=='__main__':main()
