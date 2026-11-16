"""Read-only absolute TCP / recorded joint-command replay with explicit reset modes."""
import argparse
import hashlib
import json
from pathlib import Path
import traceback


def orientation_difference_rad(actual, reference):
    """Stable XYZW relative angle, including nearly identical float32 poses."""
    import numpy as np
    a, b = np.asarray(actual,dtype=float), np.asarray(reference,dtype=float)
    vector = a[3]*b[:3]-b[3]*a[:3]-np.cross(a[:3],b[:3])
    scalar = a[3]*b[3]+np.dot(a[:3],b[:3])
    return float(2*np.arctan2(np.linalg.norm(vector),abs(scalar)))


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument('--data_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--batch_id', type=int, default=0)
    parser.add_argument('--command_mode', choices=['tcp', 'joint'], default='tcp')
    parser.add_argument('--reset_mode', choices=['fresh', 'state', 'simulation'], default='fresh')
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Choose a fresh output directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import env_config as cfg
    metadata = json.loads((args.data_dir/'environment_config.json').read_text())
    changed = [name for name, digest in metadata['source_sha256'].items()
               if hashlib.sha256((cfg.PROJECT_ROOT/name).read_bytes()).hexdigest() != digest]
    if changed:
        parser.error('Source changed; refusing a different implementation: '+', '.join(changed))
    for name, value in metadata['environment_config'].items():
        if isinstance(value, (int, float, bool)):
            setattr(cfg, name, value)
        elif isinstance(value, list) and all(isinstance(x, (int, float)) for x in value):
            setattr(cfg, name, tuple(value))
    from record_expert_data import replay_entries_by_env, write_json
    manifest = json.loads((args.data_dir/'manifest.json').read_text())
    collection = json.loads((args.data_dir/'collection_summary.json').read_text())
    entries = replay_entries_by_env([e for e in manifest['episodes'] if e['batch_id']==args.batch_id], collection['num_envs'])
    report = dict(state='starting', passed=False, original_dataset=str(args.data_dir.resolve()),
        source_matches_current=True, batch_id=args.batch_id, command_mode=args.command_mode,
        reset_mode=args.reset_mode, rows=[])
    def save():
        write_json(args.output_dir/'result.json', report)
    save()
    args.enable_cameras = True
    launcher = AppLauncher(args)
    try:
        import numpy as np
        import torch
        import h5py
        import isaaclab.sim as sim_utils
        from env_yam import create_simulation, ParallelYamScene, YamPickInsertEnv, CartesianYamEnv, DeltaCartesianYamEnv
        from env_dataset import WristCameraBatch
        np.random.seed(metadata['seed'])
        torch.manual_seed(metadata['seed'])
        if metadata['action_schema'] not in (CartesianYamEnv.ACTION_SCHEMA, DeltaCartesianYamEnv.ACTION_SCHEMA):
            raise ValueError('Unsupported action schema; refusing to guess absolute or delta semantics')
        absolute = metadata['action_schema']==CartesianYamEnv.ACTION_SCHEMA
        if args.command_mode=='joint' and not absolute:
            raise ValueError('Joint replay requires v2 recorded native targets and effort inputs')
        recordings, holes, render_steps = [], [], set()
        for entry in entries:
            with h5py.File(args.data_dir/entry['file'], 'r') as file:
                if not file.attrs['complete']:
                    raise ValueError('Cannot certify a partial episode')
                detail = json.loads(file.attrs['metadata_json'])
                holes.append(detail['initial_state']['privileged']['hole_position_base'])
                times = file['time/observation_s'][:]
                steps = np.rint((times-times[0])/cfg.PHYSICS_DT_S).astype(int)
                render_steps.update(steps.tolist())
                data = dict(actions=file['actions/tcp_pose_absolute' if absolute else 'actions/cartesian'][:],
                    poses=file['obs/ee_pose_base'][:], initial=detail['initial_state'],
                    observations={int(step): index for index, step in enumerate(steps)})
                if absolute:
                    st = file['servo/command_timestamp_s'][:]
                    data.update(servo={int(round((t-times[0])/cfg.PHYSICS_DT_S)):i for i,t in enumerate(st)},
                        native=file['servo/native_joint_position_targets'][:],
                        feedforward=file['servo/feedforward_effort'][:], limits=file['servo/drive_effort_limits'][:])
                recordings.append(data)
        sim = create_simulation(args.device)
        scene = ParallelYamScene(sim, len(entries), metadata['clearance_mm'], holes)
        origin = scene.scene.env_origins[0].cpu().numpy()
        sim.set_camera_view(np.asarray(cfg.OVERVIEW_EYE_M)+origin, np.asarray(cfg.OVERVIEW_TARGET_M)+origin)
        light = sim_utils.DomeLightCfg(intensity=cfg.LIGHT_INTENSITY)
        light.func('/World/Light', light)
        cameras = WristCameraBatch([p+'/YAM/Geometry/world/base' for p in scene.scene.env_prim_paths])
        sim.reset()
        low = YamPickInsertEnv(scene, metadata['clearance_mm'], control_period_s=metadata['servo_period_s'], max_episode_seconds=60.)
        env = CartesianYamEnv(low) if absolute else DeltaCartesianYamEnv(low)
        obs, _ = env.reset()

        def replay_once():
            nonlocal obs
            start = low.global_steps
            initial_errors = []
            for row, data in enumerate(recordings):
                initial_errors.append(float(np.linalg.norm(obs['ee_pose_base'][row,:3].cpu().numpy()-data['poses'][0,:3])))
                np.testing.assert_allclose(obs['joint_position'][row].cpu().numpy(), data['initial']['joint_position'], atol=1e-7, rtol=0)
                np.testing.assert_allclose(obs['privileged']['peg_pose_base'][row].cpu().numpy(),
                    data['initial']['privileged']['peg_pose_base'], atol=2e-6, rtol=0)
            for _ in range(8):
                cameras.capture(sim, start*low.physics_dt, force=True)
            maxima = np.zeros(len(entries))
            angular_maxima = np.zeros(len(entries))
            maximum_steps = np.zeros(len(entries), dtype=int)
            first_drift = [None]*len(entries)
            command_errors = np.zeros(len(entries))
            finger_errors = np.zeros(len(entries))
            effort_errors = np.zeros(len(entries))
            limit_errors = np.zeros(len(entries))
            regenerated_errors = np.zeros((len(entries), 4))
            first_regenerated_difference = [None]*len(entries)
            def observer(dt, current):
                step = low.global_steps-start
                if step in render_steps:
                    cameras.capture(sim, low.global_steps*low.physics_dt)
                measured = current['ee_pose_base'].cpu().numpy()
                for row, data in enumerate(recordings):
                    index = data['observations'].get(step)
                    if index is not None:
                        error = float(np.linalg.norm(measured[row,:3]-data['poses'][index,:3]))
                        angular_maxima[row] = max(angular_maxima[row],
                            orientation_difference_rad(measured[row,3:],data['poses'][index,3:]))
                        if error>maxima[row]:
                            maxima[row], maximum_steps[row] = error, step
                        if error>.0001 and first_drift[row] is None:
                            first_drift[row] = step
            if args.command_mode=='tcp':
                for tick in range(max(len(d['actions']) for d in recordings)):
                    if (args.output_dir/'STOP_REQUESTED').exists() or not launcher.app.is_running():
                        raise InterruptedError('Replay stopped')
                    issued = (torch.cat([obs['ee_pose_base'],obs['gripper_opening']],dim=1).cpu().numpy()
                        if absolute else np.zeros((len(entries),7),dtype=np.float32))
                    for row,data in enumerate(recordings):
                        if tick<len(data['actions']):
                            issued[row]=data['actions'][tick]
                    obs,_,_,_,info = env.step(torch.as_tensor(issued,device=sim.device),physics_observer=observer)
                    if absolute:
                        accepted = info['commanded_pose_base'].cpu().numpy()
                        for row,data in enumerate(recordings):
                            if tick<len(data['actions']):
                                np.testing.assert_array_equal(accepted[row],issued[row,:7])
                        actual = torch.cat([info['servo_native_joint_targets'], info['servo_feedforward_efforts'],
                            info['servo_drive_effort_limits']],dim=2).cpu().numpy()
                        stamps = info['servo_command_timestamp_s'].cpu().numpy()
                        for servo in range(len(stamps)):
                            for row,data in enumerate(recordings):
                                step = int(round((stamps[servo,row]-start*low.physics_dt)/low.physics_dt))
                                index = data['servo'].get(step)
                                if index is None:
                                    continue
                                expected = np.r_[data['native'][index], data['feedforward'][index], data['limits'][index]]
                                diff = np.abs(actual[servo,row]-expected)
                                errors = np.array([diff[:6].max(),diff[6:8].max(),diff[8:14].max(),diff[14:].max()])
                                regenerated_errors[row] = np.maximum(regenerated_errors[row], errors)
                                if np.max(errors)>1e-7 and first_regenerated_difference[row] is None:
                                    first_regenerated_difference[row] = dict(physics_step=step,
                                        arm_rad=float(errors[0]),finger_m=float(errors[1]),
                                        feedforward_nm=float(errors[2]),drive_limit_nm=float(errors[3]))
                                    print('[REGENERATED INPUT DIFFERENCE]',row,
                                        first_regenerated_difference[row],flush=True)
                    if tick%90==0:
                        print('[TCP REPLAY]',tick,maxima.tolist(),flush=True)
            else:
                native = scene.robot.articulation.data.joint_pos_target.clone()
                ff = torch.zeros((len(entries),6),device=sim.device)
                limits = torch.ones_like(ff)*scene.robot.config.arm_effort_limit_sim
                end = max(max(d['observations']) for d in recordings)
                while low.global_steps-start<end:
                    if (args.output_dir/'STOP_REQUESTED').exists() or not launcher.app.is_running():
                        raise InterruptedError('Replay stopped')
                    step = low.global_steps-start
                    for row,data in enumerate(recordings):
                        index = data['servo'].get(step)
                        if index is not None:
                            native[row]=torch.as_tensor(data['native'][index],device=sim.device)
                            ff[row]=torch.as_tensor(data['feedforward'][index],device=sim.device)
                            limits[row]=torch.as_tensor(data['limits'][index],device=sim.device)
                    opening = (-native[:,scene.robot.gripper_joint_indices].mean(dim=1)*2
                        -scene.robot.config.gripper_contact_overlap_m).clamp(0.,scene.robot.max_gripper_opening_m)
                    action = torch.cat([native[:,scene.robot.arm_joint_indices],opening[:,None]],dim=1)
                    obs,*_ = low.step(action,physics_observer=observer,native_commands=(native,ff,limits))
                    art = scene.robot.articulation
                    difference = (art.data.joint_pos_target-native).abs()
                    command_errors = np.maximum(command_errors,difference[:,scene.robot.arm_joint_indices].max(dim=1).values.cpu().numpy())
                    finger_errors = np.maximum(finger_errors,difference[:,scene.robot.gripper_joint_indices].max(dim=1).values.cpu().numpy())
                    effort_errors = np.maximum(effort_errors,(art.data.joint_effort_target[:,scene.robot.arm_joint_indices]-ff).abs().max(dim=1).values.cpu().numpy())
                    limit_errors = np.maximum(limit_errors,(art.data.joint_effort_limits[:,scene.robot.arm_joint_indices]-limits).abs().max(dim=1).values.cpu().numpy())
                    if step%480==0:
                        print('[JOINT REPLAY]',step,maxima.tolist(),flush=True)
            return [dict(env_id=row,grid_id=entry['grid_id'],original_episode_success=entry['episode_success'],
                replay_success=bool(low.success[row]),reason=low.reasons[row],max_position_difference_m=float(maxima[row]),
                max_orientation_difference_rad=float(angular_maxima[row]),
                max_error_physics_step=int(maximum_steps[row]),first_0p1mm_error_physics_step=first_drift[row],
                initial_position_difference_m=initial_errors[row],
                max_arm_command_difference_rad=float(command_errors[row]) if args.command_mode=='joint' else None,
                max_finger_command_difference_m=float(finger_errors[row]) if args.command_mode=='joint' else None,
                max_feedforward_difference_nm=float(effort_errors[row]) if args.command_mode=='joint' else None,
                max_drive_limit_difference_nm=float(limit_errors[row]) if args.command_mode=='joint' else None,
                recorded_effort_inputs_replayed=args.command_mode=='joint',
                regenerated_input_max_difference=(dict(arm_rad=float(regenerated_errors[row,0]),
                    finger_m=float(regenerated_errors[row,1]),feedforward_nm=float(regenerated_errors[row,2]),
                    drive_limit_nm=float(regenerated_errors[row,3])) if args.command_mode=='tcp' else None),
                first_regenerated_input_difference=first_regenerated_difference[row],
                max_radial_violation_m=float(low.max_radial_violation[row]),
                max_bottom_penetration_m=float(low.max_bottom_penetration[row]),
                passed=bool(entry['episode_success'] and low.success[row] and maxima[row]<=.003
                    and max(command_errors[row],finger_errors[row],effort_errors[row],limit_errors[row])<=1e-7))
                for row,entry in enumerate(entries)]
        if args.reset_mode!='fresh':
            report['priming_rows']=replay_once()
            obs,_=env.reset(reset_mode=args.reset_mode)
            cameras.reset()
        report['state']='replaying'
        save()
        report['rows']=replay_once()
        report.update(state='completed',passed=all(r['passed'] for r in report['rows']))
        save()
        print(json.dumps(report,indent=2),flush=True)
        if not report['passed']:
            raise RuntimeError('Replay failed; original data unchanged')
    except BaseException as error:
        traceback.print_exc()
        report.update(state='error',error=str(error))
        save()
        raise
    finally:
        from env_yam import close_simulation
        close_simulation(launcher.app)


if __name__=='__main__':
    main()
