"""Gymnasium bridge for HIL-SERL's fixed-gripper pixel SAC experiment."""

from pathlib import Path
import gc
import json
import sys
import time

import gymnasium as gym
import numpy as np

import env_config as cfg


DEFAULT_TRANSLATION_MM_S = 37.5
DEFAULT_ROTATION_RAD_S = .6


def speed_limits(translation=None, rotation=None):
    return (DEFAULT_TRANSLATION_MM_S if translation is None else translation,
            DEFAULT_ROTATION_RAD_S if rotation is None else rotation)


def action_units(translation=None, rotation=None, *, policy_hz=30):
    linear, angular = speed_limits(translation, rotation)
    units = f'tcp_speed_v2/{float(linear)!r}/{float(angular)!r}'
    return units if policy_hz == 30 else f'{units}/{policy_hz}Hz'


ACTION_UNITS = action_units()


def gripper_switch_penalty(opening_m, jaw):
    is_open = opening_m > .9 * cfg.GRASP_OPENING_M
    switching = (jaw < -.5 and is_open) or (jaw > .5 and not is_open)
    return -.02 if switching else 0.


def map_arm(values, translation=None, rotation=None, *, inverse=False, period_s=cfg.POLICY_PERIOD_S):
    """Map cube coordinates to a speed ball, preserving direction; invert physical commands."""
    vectors = np.asarray(values, dtype=np.float64).reshape(2, 3)
    linear, angular = speed_limits(translation, rotation)
    limits = np.array([linear / 1000., angular])[:, None] * period_s
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    peak = np.max(np.abs(vectors), axis=1, keepdims=True)
    numerator, denominator = (length, peak) if inverse else (peak, length)
    ratio = np.divide(numerator, denominator, out=np.zeros_like(length), where=denominator > 0)
    return (vectors * ratio * (1 / limits if inverse else limits)).ravel().astype(np.float32)


def ram_transition(row, translation=None, rotation=None, *, policy_hz=30):
    """Convert demonstrations from their recorded TCP commands without altering motion."""
    info = row.get('infos', {})
    units = action_units(translation, rotation, policy_hz=policy_hz)
    source = row.get('action_units', info.get('action_units'))
    if source == units:
        return row
    if policy_hz != 30 or (isinstance(source, str) and source.endswith('Hz')):
        raise ValueError(f'Replay action units {source!r} do not match {units!r}.')
    action = np.array(row['actions'], dtype=np.float32, copy=True)
    if 'cartesian_action' in info:
        delta = info['cartesian_action'][:6]
    elif source == 'ram_tcp_delta_v1':
        delta = action[:6] * np.repeat([.01, .06], 3)
    else:
        raise ValueError('Replay action units differ and physical TCP commands are missing.')
    arm = map_arm(delta, translation, rotation, inverse=True)
    if not np.isfinite(arm).all() or np.max(np.abs(arm)) > 1.000001:
        raise ValueError('Recorded TCP command exceeds configured speed; conversion would change motion.')
    action[:6] = np.clip(arm, -1., 1.)
    info = dict(info, action_units=units)
    for key in ('executed_action', 'intervene_action'):
        if key in info:
            info[key] = action[:len(info[key])].copy()
    return dict(row, actions=action, infos=info, action_units=units)

GRID_ID = 'r08_c08'
CLEARANCE_MM = 0.50
IMAGE_SIZE = 128
PREGRASP_PATH = Path(__file__).with_name('assets') / 'hil_pregrasp_r08_c08.json'
RESET_JITTER_RADIUS_M = .002


def offset_pregrasp(joints, nominal_q, nominal_peg, tcp_offset, xy, z=0.):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from env_expert import arm_forward_kinematics

    base, orientation = arm_forward_kinematics(joints, nominal_q, tcp_offset)
    target = base + np.r_[xy, z]

    def residual(q):
        position, rotation = arm_forward_kinematics(joints, q, tcp_offset)
        return np.r_[position - target, .1 * (orientation.inv() * rotation).as_rotvec()]

    lower, upper = ([float(j.find('limit').get(side)) for j in joints] for side in ('lower', 'upper'))
    solved = least_squares(residual, nominal_q, bounds=(lower, upper), max_nfev=60)
    if not solved.success or np.linalg.norm(solved.fun) > 1e-5:
        raise RuntimeError('Cannot solve randomized pregrasp TCP pose')
    position, rotation = arm_forward_kinematics(joints, solved.x, tcp_offset)
    transform = rotation * orientation.inv()
    peg = np.r_[position + transform.apply(nominal_peg[:3] - base),
                (transform * Rotation.from_quat(nominal_peg[3:])).as_quat()]
    return solved.x, peg


def couple_fingers(root):
    from pxr import PhysxSchema, Usd, UsdPhysics
    from env_yam import get_current_stage

    fingers = {prim.GetName(): prim for prim in Usd.PrimRange(get_current_stage().GetPrimAtPath(root))
               if prim.IsA(UsdPhysics.PrismaticJoint) and prim.GetName() in ('joint7', 'joint8')}
    if len(fingers) != 2:
        raise RuntimeError('Cannot resolve both YAM finger joints')
    mimic = PhysxSchema.PhysxMimicJointAPI.Apply(fingers['joint8'], 'rotX')
    mimic.CreateReferenceJointRel().SetTargets([fingers['joint7'].GetPath()])
    # PhysX enforces follower + gearing * leader + offset = 0.
    mimic.CreateGearingAttr().Set(-1.)
    mimic.CreateOffsetAttr().Set(0.)


WRIST_RESOLUTIONS = {'legacy': (256, 144), 'hd': (640, 360), '720p': (1280, 720)}


def project_insertion_target(target, pregrasp, *, xy_limit_m=.025, z_max_m=.015):
    from scipy.spatial.transform import Rotation

    bounded = target.copy()
    bounded[:, :3] = pregrasp[:, :3] + np.clip(
        target[:, :3] - pregrasp[:, :3], [-xy_limit_m, -xy_limit_m, -.110], [xy_limit_m, xy_limit_m, z_max_m])
    reference = Rotation.from_quat(pregrasp[:, 3:])
    offset = (Rotation.from_quat(target[:, 3:]) * reference.inv()).as_rotvec()
    bounded[:, 3:] = (Rotation.from_rotvec(np.clip(offset, -.12, .12)) * reference).as_quat()
    return bounded


class YamInsertion(gym.Env):
    def __init__(self, *, device='cpu', headless=False, intervention=False, manual=False, fake=False,
                 solver_profile='fast', impedance=False, impedance_profile='original',
                 reset_jitter=False, reset_jitter_mm=None, hole_jitter_mm=0.,
                 pick_and_insert=False, pick_peg_distance_mm=60., episode_timeout_s=None, learned_gripper=False,
                 hd_wrist=False, wrist_resolution=None, limit_workspace=False, max_translation_mm_s=None, wrist_crop=1.,
                 max_rotation_rad_s=None, firm_grip=None, near_start=False, policy_hz=30, diagnostics=Path('hil_serl_data/analysis/hil_yam')):
        self.action_space = gym.spaces.Box(-1., 1., shape=(7 if learned_gripper else 6,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            'state': gym.spaces.Box(-np.inf, np.inf, shape=(1, 20), dtype=np.float32),
            'wrist': gym.spaces.Box(0, 255, shape=(1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8),
        })
        self.launcher = None
        self.intervention = None
        self.manual = manual
        self.human_speed = 1.
        for limit in (max_translation_mm_s, max_rotation_rad_s):
            if limit is not None and (not np.isfinite(limit) or limit <= 0):
                raise ValueError('TCP speed limits must be finite and positive')
        self.max_translation_mm_s = max_translation_mm_s
        self.max_rotation_rad_s = max_rotation_rad_s
        self.policy_hz = policy_hz
        self.policy_period_s = 1. / policy_hz
        self.control_wall_period = self.policy_period_s
        self.learned_gripper = learned_gripper
        self.firm_grip = not (manual or learned_gripper) if firm_grip is None else firm_grip
        self.wrist_resolution = WRIST_RESOLUTIONS[wrist_resolution or ('hd' if hd_wrist else 'legacy')]
        if not 0. < wrist_crop <= 1.:
            raise ValueError('Wrist crop must be in (0, 1]')
        self.wrist_crop = wrist_crop
        self.limit_workspace = limit_workspace
        self.solver_profile = solver_profile
        self.impedance = impedance
        self.impedance_profile = impedance_profile
        if reset_jitter_mm is not None and (not np.isfinite(reset_jitter_mm) or reset_jitter_mm < 0.):
            raise ValueError('reset_jitter_mm must be finite and nonnegative')
        if not np.isfinite(hole_jitter_mm) or hole_jitter_mm < 0.:
            raise ValueError('hole_jitter_mm must be finite and nonnegative')
        if not np.isfinite(pick_peg_distance_mm) or pick_peg_distance_mm < 40.:
            raise ValueError('pick_peg_distance_mm must be finite and at least 40 mm')
        if episode_timeout_s is not None and (not np.isfinite(episode_timeout_s) or episode_timeout_s <= 0.):
            raise ValueError('episode_timeout_s must be finite and positive')
        self.pick_and_insert = bool(pick_and_insert)
        self.pick_peg_distance_m = float(pick_peg_distance_mm) / 1000.
        self.episode_timeout_s = float(
            episode_timeout_s if episode_timeout_s is not None
            else (40.0 if self.pick_and_insert else cfg.HIL_EPISODE_TIMEOUT_S))
        self.reset_jitter_radius_m = (
            float(reset_jitter_mm) / 1000. if reset_jitter_mm is not None
            else (RESET_JITTER_RADIUS_M if reset_jitter else 0.))
        self.reset_jitter = self.reset_jitter_radius_m > 0.
        self.hole_jitter_radius_m = float(hole_jitter_mm) / 1000.
        if self.pick_and_insert:
            self.workspace_xy_limit_m = max(
                .025, self.pick_peg_distance_m + self.reset_jitter_radius_m + self.hole_jitter_radius_m + .035)
            self.workspace_z_max_m = .055
        else:
            self.workspace_xy_limit_m = max(.025, self.reset_jitter_radius_m + self.hole_jitter_radius_m + .025)
            self.workspace_z_max_m = .015
        self.near_start = near_start
        if fake:
            return
        if intervention and headless:
            raise ValueError('Human intervention requires a visible simulator window')
        if intervention:
            from hil_yam_input import Intervention
            self.intervention = Intervention()
        if sys.platform == 'win32' and not headless:
            import osqp  # Load its native solver before Kit imports wheeled robot extensions.
        from isaaclab.app import AppLauncher
        kit_args = '--/app/vulkan=false' if sys.platform == 'win32' else ''
        self.launcher = AppLauncher(headless=headless, enable_cameras=True, device=device, kit_args=kit_args)
        try:
            self._build(device, Path(diagnostics))
        except BaseException:
            self.close()
            raise

    def _build(self, device, diagnostics):
        import isaaclab.sim as sim_utils
        import torch
        from scipy.spatial.transform import Rotation
        from env_dataset import WristCameraBatch
        from env_workspace_grid import get_grid_point
        from env_yam import CartesianYamEnv, ParallelYamScene, YamPickInsertEnv, create_simulation

        self.diagnostics = diagnostics
        torch.manual_seed(0)
        # Match the existing Lab 2.1 demonstration collector.
        for name, value in cfg.EXPERT_FAST_OVERRIDES.items():
            setattr(cfg, name, value)
        # The held peg settles shallower than the open-gripper reference.
        # This target stays above the 32 mm hole bottom.
        cfg.INSERTION_COMMAND_DEPTH_M = 0.0313
        if self.solver_profile == 'fast':
            for name, value in cfg.COLLECTION_SOLVER_PROFILES['low_iter_candidate'].items():
                setattr(cfg, name, value)
        elif self.solver_profile != 'reference':
            raise ValueError(f'Unknown solver profile: {self.solver_profile}')
        self.sim = create_simulation(device)
        hole = np.asarray(get_grid_point(GRID_ID)['hole_position_m'])
        self.nominal_hole = hole.copy()
        if self.pick_and_insert:
            target = hole + np.array([0., -0.5 * self.pick_peg_distance_m, .055])
            self.sim.set_camera_view(target + np.array([.24, .22, .14]), target)
        else:
            target = hole + np.array([0., 0., .065])
            self.sim.set_camera_view(target + np.array([.20, .22, .10]), target)
        light = sim_utils.DomeLightCfg(intensity=cfg.LIGHT_INTENSITY)
        light.func('/World/Light', light)
        hole_mouth = hole + np.array([0., 0., cfg.WORKPIECE_HEIGHT_M])
        fill_offset = np.array([.11, .14, .13])
        # A disk emits along its local -Z axis. Light the hole from the
        # side so the gripper does not sit directly in the beam.
        aim, _ = Rotation.align_vectors(-fill_offset / np.linalg.norm(fill_offset), [0., 0., -1.])
        x, y, z, w = aim.as_quat()
        fill = sim_utils.DiskLightCfg(intensity=1800., radius=.035)
        fill.func('/World/HoleFillLight', fill, translation=tuple(hole_mouth + fill_offset),
                  orientation=(w, x, y, z))
        self.scene = ParallelYamScene(self.sim, 1, CLEARANCE_MM, [hole], highlight_hole=True,
                                      firm_grip=self.firm_grip,
                                      movable_workpiece=self.hole_jitter_radius_m > 0.)
        couple_fingers(self.scene.scene.env_prim_paths[0] + '/YAM')
        self.camera = WristCameraBatch([path + '/YAM/Geometry/world/base' for path in self.scene.scene.env_prim_paths],
                                       resolution=self.wrist_resolution, rgb_only=True)
        self.sim.reset()
        seed = json.loads(PREGRASP_PATH.read_text(encoding='utf-8'))
        self.nominal_joints = np.asarray(seed['joints'])
        self.nominal_peg = np.asarray(seed['peg_pose'])
        self.closed_opening = seed['opening']
        if self.reset_jitter or self.near_start or self.pick_and_insert:
            import xml.etree.ElementTree as ET
            robot_cfg = self.scene.robot.config
            urdf = ET.parse(robot_cfg.cumotion_dir / robot_cfg.urdf_filename).getroot()
            self.reset_arm_joints = [urdf.find(f"joint[@name='joint{i}']") for i in range(1, 7)]
        if not all(check['passed'] for check in self.scene.validate_workpiece_colliders()):
            raise RuntimeError('Workpiece collider verification failed')
        servo_hz = 60 if self.solver_profile == 'fast' and not self.impedance else 240
        self.low = YamPickInsertEnv(self.scene, CLEARANCE_MM, control_period_s=1/servo_hz,
                                    max_episode_seconds=self.episode_timeout_s,
                                    require_release=self.manual or self.learned_gripper,
                                    success_depth_m=(cfg.HIL_SUCCESS_DEPTH_M if self.policy_hz == 30
                                                     and (self.manual or self.learned_gripper)
                                                     else cfg.HIL_FIXED_SUCCESS_DEPTH_M))
        self.low.lean_step = self.solver_profile == 'fast'
        self.low.hil_held_insertion = not self.low.require_release
        self.low.release_use_tip = self.policy_hz == 10 and self.low.require_release
        if self.pick_and_insert:
            # Table peg center starts at 25 mm and must reach >= 57 mm to clear the 32 mm workpiece.
            self.low.lift_height_m = 0.050
        self.low.enforce_contact_history = False
        self.low.enforce_radial_history = False
        if self.solver_profile == 'fast':
            # Estimate held-peg speed over one policy interval to suppress solver jitter.
            self.low.held_speed_window_steps = round(cfg.POLICY_PERIOD_S / self.low.physics_dt)
        self.cartesian = CartesianYamEnv(self.low, impedance=self.impedance,
                                        impedance_profile=self.impedance_profile,
                                        policy_period_s=self.policy_period_s)
        self.warm_camera = True
        self._reset_count = 0

    def _settle_pregrasp(self, joints, pose, *, reset_physics):
        import torch
        from env_yam import tensor, xyzw_to_wxyz

        if reset_physics:
            self.sim.reset()
            self.cartesian = type(self.cartesian)(self.low, impedance=self.impedance,
                                                  impedance_profile=self.impedance_profile,
                                                  policy_period_s=self.policy_period_s)
            self.warm_camera = True
        self._reset_count = 0

        joint_defaults = tensor(self.scene.robot.articulation.data.default_joint_pos)
        joint_defaults[0] = joint_defaults.new_tensor(joints)
        peg_defaults = tensor(self.scene.peg.data.default_root_state)
        peg_defaults[0, :3] = peg_defaults.new_tensor(pose[:3])
        peg_defaults[0, 3:7] = xyzw_to_wxyz(peg_defaults.new_tensor(pose[3:]))
        self.raw, _ = self.cartesian.reset()
        self.opening = self.closed_opening
        self.expert = None
        command = torch.zeros((1, 7), device=self.low.device)
        command[0, 6] = self.opening
        peg_start = self.raw['privileged']['peg_pose_base'][0, :3]
        policy_servo_steps = self.cartesian.servo_steps
        self.cartesian.servo_steps = round(cfg.POLICY_PERIOD_S / self.low.control_period)
        try:
            for _ in range(4):
                self.raw, _, _, _, _ = self.cartesian.step(command)
        finally:
            self.cartesian.servo_steps = policy_servo_steps
        peg_now = self.raw['privileged']['peg_pose_base'][0, :3]
        return float((peg_now - peg_start).norm()) <= cfg.MAX_HOLD_SLIP_M

    def _settle_table_start(self, joints, pose, *, reset_physics):
        import torch
        from env_yam import tensor, xyzw_to_wxyz

        if reset_physics:
            self.sim.reset()
            self.cartesian = type(self.cartesian)(self.low, impedance=self.impedance,
                                                  impedance_profile=self.impedance_profile,
                                                  policy_period_s=self.policy_period_s)
            self.warm_camera = True
        self._reset_count = 0

        joint_defaults = tensor(self.scene.robot.articulation.data.default_joint_pos)
        joint_defaults[0] = joint_defaults.new_tensor(joints)
        peg_defaults = tensor(self.scene.peg.data.default_root_state)
        peg_defaults[0, :3] = peg_defaults.new_tensor(pose[:3])
        peg_defaults[0, 3:7] = xyzw_to_wxyz(peg_defaults.new_tensor(pose[3:]))
        self.raw, _ = self.cartesian.reset()
        self.opening = cfg.GRASP_OPENING_M
        self.expert = None
        command = torch.zeros((1, 7), device=self.low.device)
        command[0, 6] = self.opening
        policy_servo_steps = self.cartesian.servo_steps
        self.cartesian.servo_steps = round(cfg.POLICY_PERIOD_S / self.low.control_period)
        try:
            for _ in range(4):
                self.raw, _, _, _, _ = self.cartesian.step(command)
        finally:
            self.cartesian.servo_steps = policy_servo_steps
        peg_now = self.raw['privileged']['peg_pose_base'][0, :3].cpu().numpy()
        return float(np.linalg.norm(peg_now - pose[:3])) <= 0.005

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self._reset_count += 1
        if self._reset_count % 15 == 0:
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.reset_xy_offset = np.zeros(2)
        self.hole_xy_offset = np.zeros(2)
        self.pregrasp_reset_retries = 0
        joints = self.nominal_joints.copy()
        pose = self.nominal_peg
        robot = self.scene.robot
        z_offset = (options or {}).get('pregrasp_z_offset_m', -.0495 if self.near_start else 0.)
        if self.hole_jitter_radius_m > 0.:
            if options and 'hole_xy_offset_m' in options:
                hxy = np.asarray(options['hole_xy_offset_m'], dtype=float)
                if hxy.shape != (2,) or not np.isfinite(hxy).all() or np.linalg.norm(hxy) > self.hole_jitter_radius_m + 1e-8:
                    raise ValueError('Recorded hole offset must be inside the hole jitter disk')
                self.hole_xy_offset = hxy.copy()
            else:
                angle = self.np_random.uniform(0., 2. * np.pi)
                radius = self.hole_jitter_radius_m * np.sqrt(self.np_random.random())
                self.hole_xy_offset = radius * np.array([np.cos(angle), np.sin(angle)])
            hole_pos = self.nominal_hole + np.array([self.hole_xy_offset[0], self.hole_xy_offset[1], 0.])
            self.scene.set_workpiece_positions([hole_pos])
        else:
            hole_pos = self.nominal_hole.copy()

        if self.pick_and_insert:
            nominal_table_xy = self.nominal_hole[:2] + np.array([0., -self.pick_peg_distance_m])
            if self.reset_jitter:
                if options and 'reset_xy_offset_m' in options:
                    xy = np.asarray(options['reset_xy_offset_m'], dtype=float)
                    if xy.shape != (2,) or not np.isfinite(xy).all() or np.linalg.norm(xy) > self.reset_jitter_radius_m + 1e-8:
                        raise ValueError('Recorded reset offset must be inside the jitter disk')
                    self.reset_xy_offset = xy.copy()
                else:
                    for _ in range(32):
                        angle = self.np_random.uniform(0., 2. * np.pi)
                        radius = self.reset_jitter_radius_m * np.sqrt(self.np_random.random())
                        cand = radius * np.array([np.cos(angle), np.sin(angle)])
                        if np.linalg.norm((nominal_table_xy + cand) - hole_pos[:2]) >= 0.038:
                            self.reset_xy_offset = cand
                            break
            peg_xy = nominal_table_xy + self.reset_xy_offset
            pose = np.array([peg_xy[0], peg_xy[1], cfg.PEG_LENGTH_M / 2., 0., 0., 0., 1.], dtype=float)
            ids = robot.arm_joint_indices
            tcp_xy_delta = peg_xy - self.nominal_hole[:2]
            joints[ids], _ = offset_pregrasp(self.reset_arm_joints, self.nominal_joints[ids],
                                             self.nominal_peg, robot.config.ee_position_in_gripper_m,
                                             tcp_xy_delta, -0.035)
            joints[robot.gripper_joint_indices] = robot.opening_to_joint_position(cfg.GRASP_OPENING_M)
            settled = self._settle_table_start(joints, pose, reset_physics=bool(options and options.get('reset_physics')))
            if not settled:
                self.pregrasp_reset_retries += 1
                settled = self._settle_table_start(joints, pose, reset_physics=True)
            if not settled:
                raise RuntimeError('Table peg could not settle during pick-and-insert reset')
            z_offset = 0.
        else:
            if self.reset_jitter:
                angle = self.np_random.uniform(0., 2. * np.pi)
                radius = self.reset_jitter_radius_m * np.sqrt(self.np_random.random())
                self.reset_xy_offset = radius * np.array([np.cos(angle), np.sin(angle)])
                if options and 'reset_xy_offset_m' in options:
                    xy = np.asarray(options['reset_xy_offset_m'], dtype=float)
                    if xy.shape != (2,) or not np.isfinite(xy).all() or np.linalg.norm(xy) > self.reset_jitter_radius_m + 1e-8:
                        raise ValueError('Recorded reset offset must be inside the jitter disk')
                    self.reset_xy_offset = xy.copy()
            if self.reset_jitter or z_offset:
                ids = robot.arm_joint_indices
                joints[ids], pose = offset_pregrasp(self.reset_arm_joints, self.nominal_joints[ids],
                                                    self.nominal_peg, robot.config.ee_position_in_gripper_m,
                                                    self.reset_xy_offset, z_offset)

            settled = self._settle_pregrasp(joints, pose, reset_physics=bool(options and options.get('reset_physics')))
            if not settled:
                print('[HIL] Pregrasp slipped; retrying the same start after clearing PhysX.', flush=True)
                self.pregrasp_reset_retries += 1
                settled = self._settle_pregrasp(joints, pose, reset_physics=True)
            if not settled and self.reset_jitter and not z_offset and not (options and 'reset_xy_offset_m' in options):
                print('[HIL] Retrying pregrasp from the nominal position.', flush=True)
                self.pregrasp_reset_retries += 1
                self.reset_xy_offset.fill(0.)
                settled = self._settle_pregrasp(self.nominal_joints, self.nominal_peg, reset_physics=True)
            if not settled:
                raise RuntimeError('Peg could not hold its pregrasp pose after PhysX reset retries')
        self.low.episode_steps.zero_()
        self.raw = self.cartesian.boundary_observation = self.low.get_observations()
        if self.low.require_release:
            self.low.release_eligible[0] = False
        self.grasp_offset = self._peg_in_tcp()
        self.done = False
        self.source_steps = dict(keyboard=0, xbox=0, ps2=0)
        if self.intervention:
            self.intervention.reset()
        if self.warm_camera:
            for _ in range(8):
                self.camera.capture(self.sim, float(self.raw['physics_timestamp_s'][0]), force=True)
            self.warm_camera = False
        if self.limit_workspace:
            self.workspace_reference = self.raw['ee_pose_base'].cpu().numpy().copy()
            self.workspace_reference[:, 2] -= z_offset
        observation = self._observation(self.low._observation_row(self.raw, 0))
        if not observation['wrist'].any():
            raise RuntimeError('Wrist camera returned a black image after reset')
        start_height_mm = float(self.insertion_geometry()['tip_offset_m'][2] * 1000)
        if self.near_start:
            print(f'[HIL] Reset peg tip: {start_height_mm:.2f} mm above hole', flush=True)
        if self.hole_jitter_radius_m > 0.:
            hx, hy = self.hole_xy_offset * 1000.
            print(f'[HIL] Reset hole offset: X {hx:+.2f} mm, Y {hy:+.2f} mm', flush=True)
        return observation, dict(clearance_mm=CLEARANCE_MM, grid_id=GRID_ID, solver_profile=self.solver_profile,
                                 start_height_mm=start_height_mm,
                                 reset_xy_offset_m=self.reset_xy_offset.tolist(),
                                 hole_xy_offset_m=self.hole_xy_offset.tolist(),
                                 hole_position_m=self.scene.workpiece_positions[0].tolist(),
                                 pregrasp_reset_retries=self.pregrasp_reset_retries,
                                 physics_device=str(self.low.device))

    def _observation(self, obs):
        from PIL import Image

        frame = self.camera.capture(self.sim, float(obs['physics_timestamp_s']))[0]['rgb']
        height, width = frame.shape[:2]
        size = max(1, round(min(height, width) * self.wrist_crop))
        top, left = (height - size) // 2, (width - size) // 2
        crop = frame[top:top + size, left:left + size]
        self.wrist_display_rgb = crop if self.wrist_crop < 1. else frame
        rgb = np.asarray(Image.fromarray(crop).resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR))
        state = np.concatenate([obs[key].cpu().numpy() for key in
                                ('joint_position', 'joint_velocity', 'ee_pose_base', 'gripper_opening')])
        return dict(state=state[None], wrist=rgb[None].copy())

    def expert_action(self):
        if self.expert is None:
            from env_expert import ParallelExpert

            episode = int(self.raw['episode_id'][0])
            self.expert = ParallelExpert(self.scene, self.diagnostics / f'episode_{episode:06d}',
                                         CLEARANCE_MM, observation=self.raw, pregrasp_opening=self.opening)
        command = self.expert.get_cartesian_actions(self.cartesian.period, observation=self.raw)
        if self.impedance:
            from env_yam import bound_expert_reference, compose_target, encode_reference

            measured = self.raw['ee_pose_base'].cpu().numpy()
            issued = compose_target(measured, command.cpu().numpy())
            anchor = self.cartesian.impedance_target.cpu().numpy()
            relative = encode_reference(anchor, issued, command[:, 6].cpu().numpy())
            command = command.new_tensor(bound_expert_reference(relative)[0])
        action = map_arm(command[0, :6].cpu().numpy(), self.max_translation_mm_s,
                         self.max_rotation_rad_s, inverse=True, period_s=self.policy_period_s).reshape(2, 3)
        return (action / np.maximum(1., np.abs(action).max(axis=1, keepdims=True))).ravel()

    def step(self, action):
        return self._step(action)

    def step_expert(self):
        result = self._step(self.expert_action(), scripted=True)
        worker = self.expert.experts[0]
        if worker.finished and not result[4]['success']:
            raise RuntimeError(f'Scripted insertion failed at {worker.stages[worker.stage_index][0]}')
        return result

    def _step(self, action, *, scripted=False):
        import torch

        if not self.launcher.app.is_running():
            raise InterruptedError('Simulator window closed')
        if self.done:
            raise RuntimeError('reset() required after the episode ends')
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f'Expected finite action coordinates of shape {self.action_space.shape}')
        jaw = int(np.rint(np.clip(action[6], -1., 1.))) if self.learned_gripper else 0
        action = action[:6]
        source = 'scripted' if scripted else 'policy'
        if self.intervention and not scripted:
            device, override = self.intervention.read(self.control_wall_period,
                                                      manual=self.manual or self.learned_gripper)
            if device is not None:
                if self.source_steps[device] == 0:
                    print(f'[HIL] {device} input received', flush=True)
                source, action = device, override.copy()
                action[2] *= self.human_speed
                self.source_steps[source] += 1
                if self.learned_gripper or self.manual:
                    requested = self.intervention.jaw
                    jaw = 0 if requested is None else (1 if requested else -1)
        grasp_penalty = 0.
        if self.learned_gripper and self.policy_hz == 10:
            opening_m = float(self.raw['gripper_opening'][0, 0])
            grasp_penalty = gripper_switch_penalty(opening_m, jaw)
        premature_release = False
        if self.low.require_release and jaw:
            if jaw < 0:
                self.low.release_eligible[0] = False
            elif self.opening == self.closed_opening:
                if self.pick_and_insert and not bool(self.low.was_lifted[0]):
                    self.low.release_eligible[0] = False
                    print(f'[HIL] Open before lift (peg_z {float(self.raw["privileged"]["peg_pose_base"][0, 2]) * 1000:.1f} mm < '
                          f'{self.low.lift_height_m * 1000:.0f} mm); allowing re-grasp.', flush=True)
                else:
                    geometry = self.insertion_geometry()
                    slip = 0. if self.pick_and_insert else np.linalg.norm(self._peg_in_tcp() - self.grasp_offset)
                    slip_exceeded = (not self.pick_and_insert) and slip > cfg.MAX_HOLD_SLIP_M
                    inside = self._release_inside(geometry)
                    self.low.release_eligible[0] = (inside
                                                    and geometry['depth'] >= self.low.success_depth_m
                                                    and (self.policy_hz == 10 or not slip_exceeded))
                    if self.policy_hz == 10:
                        premature_release = not self.low.release_eligible[0]
                        if slip_exceeded:
                            print(f'[HIL] Warning: peg slip at opening {slip * 1000:.2f} mm '
                                  f'exceeds {cfg.MAX_HOLD_SLIP_M * 1000:g} mm', flush=True)
                        print(f"[HIL] Open: depth {geometry['depth'] * 1000:.2f} mm, "
                              f"tip_inside={inside}, lifted={bool(self.low.was_lifted[0])}, "
                              f"eligible={bool(self.low.release_eligible[0])}", flush=True)
        if jaw:
            self.opening = cfg.GRASP_OPENING_M if jaw > 0 else self.closed_opening
        action, cartesian_action = self._cartesian_command(action, source)
        command = torch.as_tensor(cartesian_action[None],
                                  device=self.low.device, dtype=torch.float32)
        terminal = None

        def capture_terminal(obs):
            nonlocal terminal
            terminal = self._observation(obs)

        def observe_expert(dt, obs):
            self.expert.observe(dt, observation=obs)

        def project_target(target):
            return project_insertion_target(target, self.workspace_reference,
                                            xy_limit_m=self.workspace_xy_limit_m,
                                            z_max_m=self.workspace_z_max_m)

        self.low.terminal_observer = capture_terminal
        try:
            self.raw, reward, terminated, truncated, low_info = self.cartesian.step(
                command, physics_observer=observe_expert if scripted else None,
                project_target=project_target if self.limit_workspace else None)
        finally:
            self.low.terminal_observer = None
        terminated, truncated = bool(terminated[0]), bool(truncated[0])
        observation = (terminal if terminated or truncated
                       else self._observation(self.low._observation_row(self.raw, 0)))
        if premature_release:
            terminated, truncated = True, False
        self.done = terminated or truncated
        fingers = self.raw['diagnostics']['joint_pos'][0, self.scene.robot.gripper_joint_indices]
        info = dict(action_units=action_units(self.max_translation_mm_s, self.max_rotation_rad_s,
                                             policy_hz=self.policy_hz),
                    success=bool(low_info['success'][0]), reason=low_info['reason'][0],
                    action_source=source, executed_action=action.copy(), cartesian_action=cartesian_action,
                    intervened=source in self.source_steps, clearance_mm=CLEARANCE_MM, grid_id=GRID_ID,
                    solver_profile=self.solver_profile, firm_grip=self.firm_grip,
                    arm_control='tcp_impedance' if self.impedance else 'position_ik',
                    impedance_profile=self.impedance_profile if self.impedance else None,
                    reset_xy_offset_m=self.reset_xy_offset.tolist(),
                    hole_xy_offset_m=self.hole_xy_offset.tolist(),
                    hole_position_m=self.scene.workpiece_positions[0].tolist(),
                    pick_and_insert=self.pick_and_insert,
                    was_lifted=bool(self.low.was_lifted[0]),
                    workspace_limited=self.limit_workspace,
                    pregrasp_reset_retries=self.pregrasp_reset_retries,
                    wrist_render_size=list(self.wrist_resolution),
                    contact_history_enforced=self.low.enforce_contact_history,
                    radial_history_enforced=self.low.enforce_radial_history,
                    finger_sync_error_m=float((fingers[0] - fingers[1]).abs()),
                    physics_device=str(self.low.device),
                    peg_speed_m_s=float(self.raw['privileged']['peg_linear_velocity'][0].norm()),
                    max_radial_violation_m=float(low_info['max_radial_violation_m'][0]),
                    max_bottom_penetration_m=float(low_info['max_bottom_penetration_m'][0]))
        if premature_release:
            info.update(success=False, reason='premature_release')
        if self.learned_gripper:
            info['executed_action'] = np.append(action, np.float32(jaw))
            info['grasp_penalty'] = grasp_penalty
        if self.low.require_release:
            info['release_eligible'] = bool(self.low.release_eligible[0])
        if not self.low.require_release or self.policy_hz == 10:
            geometry = self.insertion_geometry()
            from env_task import held_hil_inside
            top_z = self.scene.workpiece_positions[0][2] + cfg.WORKPIECE_HEIGHT_M
            info['success_depth_mm'] = 1000. * self.low.success_depth_m
            info['tip_depth_mm'] = 1000. * geometry['depth']
            info['tip_offset_mm'] = (geometry['tip_offset_m'] * 1000.).tolist()
            if self.low.require_release:
                info['release_inside'] = self._release_inside(geometry)
                info['release_settle_s'] = float(self.low.settle_seconds[0])
            info['held_inside'] = held_hil_inside(geometry, self.scene.hole_radius_m, top_z)
            info['inserted_depth_mm'] = info['tip_depth_mm'] if info['held_inside'] else 0.
            info['peg_slip_mm'] = float(1000. * np.linalg.norm(self._peg_in_tcp() - self.grasp_offset))
        # Upstream uses this key for the replay action and to route samples to its demo buffer.
        idle_since = self.intervention.idle_since if self.intervention else None
        if info['intervened'] and (self.done or idle_since is None or time.monotonic() - idle_since <= .5):
            info['intervene_action'] = info['executed_action'].copy()
        if self.done:
            info['device_intervention_steps'] = dict(self.source_steps)
        return observation, 0. if premature_release else float(reward[0]), terminated, truncated, info

    def _cartesian_command(self, action, source):
        normalized = np.clip(action, -1., 1.).astype(np.float32)
        delta = map_arm(normalized, self.max_translation_mm_s, self.max_rotation_rad_s,
                        period_s=self.policy_period_s)
        return normalized, np.r_[delta, self.opening].astype(np.float32)

    def _peg_in_tcp(self):
        from scipy.spatial.transform import Rotation

        tcp = self.raw['ee_pose_base'][0].cpu().numpy()
        peg = self.raw['privileged']['peg_pose_base'][0, :3].cpu().numpy()
        return Rotation.from_quat(tcp[3:]).inv().apply(peg - tcp[:3])

    def _release_inside(self, geometry):
        from env_task import tip_inside_hole

        if self.low.release_use_tip:
            return tip_inside_hole(geometry, self.scene.workpiece_positions[0], self.scene.hole_radius_m)
        return bool(geometry['geometry_inside'])

    def insertion_geometry(self):
        from scipy.spatial.transform import Rotation
        from env_task import peg_geometry

        pose = self.raw['privileged']['peg_pose_base'][0].cpu().numpy()
        top = self.scene.workpiece_positions[0] + np.array([0., 0., cfg.WORKPIECE_HEIGHT_M])
        geometry = peg_geometry(pose[:3], Rotation.from_quat(pose[3:]).apply([0., 0., 1.]),
                                top, self.scene.hole_radius_m, self.low.peg_diameter)
        geometry['tip_offset_m'] = geometry['tip'] - top
        return geometry

    def close(self):
        if self.intervention is not None:
            self.intervention.close()
        if self.launcher is not None:
            from env_yam import close_simulation
            sim = getattr(self, 'sim', None)
            if sim is not None:
                # Lab 2.1's timeline STOP handler otherwise renders while paused
                # and waits for a GUI Play event during shutdown.
                sim._disable_app_control_on_stop_handle = True
            close_simulation(self.launcher.app)
            self.launcher = None
