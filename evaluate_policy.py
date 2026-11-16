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
    p.add_argument('--runtime_profile',choices=['reference_gpu192','fast_cpu16','fast_cpu32'])
    p.add_argument('--solver_iterations',type=int,choices=[4,8,16,32,64,96,128,192])
    p.add_argument('--diagnostic_reference',type=Path)
    p.add_argument('--diagnostic_seconds',type=float,default=None)
    p.add_argument('--record_video',action='store_true')
    p.add_argument('--video_dir',type=Path)
    p.add_argument('--policy_device',default=None,help='Inference device; defaults to simulation --device')
    p.add_argument('--render_device',default=None,help='Optional renderer CUDA device, independent of CPU physics')
    args=p.parse_args()
    from simulation_runtime import resolve_runtime
    args.device,args.solver_iterations=resolve_runtime(args.runtime_profile,args.device,args.solver_iterations)
    if args.runtime_profile and args.device=='cpu':
        args.policy_device=args.policy_device or 'cuda:0';args.render_device=args.render_device or 'cuda:0'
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
    video=None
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
        overview=None
        if args.record_video or args.video_dir:
            from rollout_video import OverviewCamera,RolloutVideoRecorder
            overview=OverviewCamera(scene)
        sim.reset()
        checks=scene.validate_workpiece_colliders()
        if not all(c['passed'] for c in checks):raise RuntimeError('Collider validation failed')
        low=YamPickInsertEnv(scene,metadata['clearance_mm'],control_period_s=1/round(1/metadata['servo_period_s']),max_episode_seconds=args.max_episode_seconds)
        env=CartesianYamEnv(low)
        if args.runtime_profile and args.runtime_profile.startswith('fast_cpu'):
            low.include_diagnostics=False;low.lean_step=True;env.capture_servo_trace=False
        obs,_=env.reset(reset_mode='simulation')
        if overview is not None:
            overview.initialize_view()
            for _ in range(8):
                cameras.capture(sim,low.global_steps*low.physics_dt,force=True);overview.capture(low.global_steps*low.physics_dt)
            video=RolloutVideoRecorder(args.video_dir or out/'videos',args.grid_ids,args.execution_horizon,algorithm=model.config['model']['algorithm'])
        reference=None
        if args.diagnostic_reference:
            import h5py
            from PIL import Image
            with h5py.File(args.diagnostic_reference,'r') as f:
                reference=dict(tcp=f['obs/ee_pose_base'][:],actions=f['actions/tcp_pose_absolute'][:],rgb0=f['obs/images/rgb'][0])
            for _ in range(8):cameras.capture(sim,low.global_steps*low.physics_dt,force=True)
        horizon=model.config['model']['observation_horizon'];history=deque(maxlen=horizon)
        rows=[]
        for grid,pos in zip(args.grid_ids,positions):
            top=np.array(pos);top[2]+=cfg.WORKPIECE_HEIGHT_M
            rows.append(RolloutMetrics(grid,'train' if grid in split['groups']['train'] else 'val',top,scene.hole_radius_m,low.peg_diameter))
        done=np.zeros(len(rows),dtype=bool);chunk=None;index=0
        report.update(state='running',algorithm=model.config['model']['algorithm'],device=args.device,policy_device=str(model.device),render_device=args.render_device or args.device,
            initial_pose=cfg.INITIAL_POSE_PROFILE,initial_joint_positions=cfg.INITIAL_ARM_JOINT_POSITIONS,
            solver_position_iterations=cfg.SCENE_MIN_POSITION_ITERATIONS,recorded_solver_position_iterations=metadata['environment_config'].get('SCENE_MIN_POSITION_ITERATIONS'),
            runtime_profile_sha256=hashlib.sha256((cfg.PROJECT_ROOT/'simulation_runtime.py').read_bytes()).hexdigest(),physics_hz=round(1/low.physics_dt),servo_hz=round(1/metadata['servo_period_s']),
            evaluation_source_sha256={name:hashlib.sha256((cfg.PROJECT_ROOT/name).read_bytes()).hexdigest() for name in metadata['source_sha256']},
            training_source_sha256=metadata['source_sha256'],source_match=False)
        report['source_match']=report['evaluation_source_sha256']==report['training_source_sha256']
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
            if model.config['model'].get('state_representation')=='tcp_rotation6d_opening':
                from pose_repr import pose8_to_10
                state=torch.from_numpy(pose8_to_10(torch.cat([obs['ee_pose_base'],obs['gripper_opening']],dim=1).cpu().numpy()))
            else:
                state=torch.cat([obs['joint_position'],obs['gripper_opening']],dim=1).cpu()
            history.append((torch.from_numpy(rgb).float()/255.,state))
            while len(history)<horizon:history.appendleft(history[0])
            charge('observation_preparation',stamp)
            if chunk is None or index>=min(args.execution_horizon,chunk.shape[1]):
                observations={'rgb':torch.stack([x[0] for x in history],dim=1),'state':torch.stack([x[1] for x in history],dim=1)}
                stamp=time.perf_counter();_,chunk=model.predict(observations,allow_invalid=True);charge('policy_inference',stamp);inference_calls+=1;index=0
                invalid=~np.isfinite(chunk).all(axis=(1,2))
                for row in np.flatnonzero(invalid & ~done):
                    done[row]=True;rows[row].row.update(state='completed',task_success=False,reason='invalid_policy_action')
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
                normalized=model.normalizer.transform(pose8_to_10(current),'state')
                j=min(tick,len(reference['actions'])-1)
                entry=dict(tick=tick,simulation_s=float(obs['episode_time_s'][0]),action=action[0].tolist(),tcp=current[0].tolist(),peg=poses[0].tolist(),normalized_state=normalized[0].tolist(),reference_action=reference['actions'][j].tolist(),reference_tcp=reference['tcp'][min(tick+1,len(reference['tcp'])-1)].tolist())
                with (out/'diagnostic_trace.jsonl').open('a') as stream:stream.write(json.dumps(entry)+'\n')
            if video is not None:
                trace=dict(tick=tick,simulation_s=obs['episode_time_s'].cpu().tolist(),actions=action.tolist(),tcp=obs['ee_pose_base'].cpu().tolist(),opening=obs['gripper_opening'].cpu().tolist(),peg=poses.tolist())
                with (out/'video_trace.jsonl').open('a') as stream:stream.write(json.dumps(trace)+'\n')
            for row,m in enumerate(rows):
                if done[row]:continue
                m.update(poses[row],float(obs['episode_time_s'][row]),low.max_radial_violation[row],low.max_bottom_penetration[row])
                if bool(terminated[row] or truncated[row]):
                    done[row]=True;m.row.update(state='completed',task_success=bool(info['success'][row]),reason=info['reason'][row])
            report.update(policy_tick=tick+1,rows=[m.row for m in rows],summary=summarize([m.row for m in rows]),phase_seconds=phase_seconds,inference_calls=inference_calls,loop_wall_s=time.perf_counter()-loop_start,updated_unix_s=time.time())
            if tick%10==0 or done.all():save(out/'status.json',report)
            if done.all():break
            if args.diagnostic_seconds is not None and float(obs['episode_time_s'][0])>=args.diagnostic_seconds:break
        for row,m in enumerate(rows):
            if not done[row]:m.row.update(state='completed',task_success=False,reason='diagnostic_time_limit' if args.diagnostic_seconds is not None else 'policy_timeout')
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
        if video is not None:video.close()
        from env_yam import close_simulation
        close_simulation(launcher.app)
if __name__=='__main__':main()
