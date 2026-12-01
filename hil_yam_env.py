"""Gymnasium bridge for HIL-SERL's fixed-gripper pixel SAC experiment."""

from pathlib import Path
import sys

import gymnasium as gym
import numpy as np

import env_config as cfg


ACTION_SCALE = np.repeat(
    np.asarray([cfg.CARTESIAN_MAX_TRANSLATION_M, cfg.CARTESIAN_MAX_ROTATION_RAD], np.float32), 3)
GRID_ID = 'r08_c08'
CLEARANCE_MM = 0.50
IMAGE_SIZE = 128


class YamInsertion(gym.Env):
    def __init__(self, *, device='cuda:0', headless=False, intervention=False, fake=False,
                 diagnostics=Path('outputs/hil_yam')):
        self.action_space = gym.spaces.Box(-1., 1., shape=(6,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            'state': gym.spaces.Box(-np.inf, np.inf, shape=(1, 20), dtype=np.float32),
            'wrist': gym.spaces.Box(0, 255, shape=(1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8),
        })
        self.launcher = None
        self.intervention = None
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
        self.sim = create_simulation(device)
        self.sim.set_camera_view(cfg.OVERVIEW_EYE_M, cfg.OVERVIEW_TARGET_M)
        light = sim_utils.DomeLightCfg(intensity=cfg.LIGHT_INTENSITY)
        light.func('/World/Light', light)
        self.scene = ParallelYamScene(self.sim, 1, CLEARANCE_MM, [get_grid_point(GRID_ID)['hole_position_m']])
        self.camera = WristCameraBatch([path + '/YAM/Geometry/world/base' for path in self.scene.scene.env_prim_paths])
        self.sim.reset()
        if not all(check['passed'] for check in self.scene.validate_workpiece_colliders()):
            raise RuntimeError('Workpiece collider verification failed')
        self.low = YamPickInsertEnv(self.scene, CLEARANCE_MM, control_period_s=1/240,
                                    max_episode_seconds=20., require_release=False)
        self.cartesian = CartesianYamEnv(self.low)
        self.warm_camera = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        from env_expert import ParallelExpert

        self.raw, _ = self.cartesian.reset()
        self.expert = ParallelExpert(self.scene, self.diagnostics / f'episode_{int(self.raw["episode_id"][0]):06d}',
                                    CLEARANCE_MM, observation=self.raw)
        worker = self.expert.experts[0]
        # Reset performs the physical pickup and transfer. The policy starts above the hole.
        for _ in range(3600):
            command = self.expert.get_cartesian_actions(self.cartesian.period, observation=self.raw)
            self.raw, _, terminated, truncated, _ = self.cartesian.step(
                command, physics_observer=lambda dt, obs: self.expert.observe(dt, observation=obs))
            if worker.finished or bool(terminated[0] or truncated[0]):
                raise RuntimeError(f'Pregrasp reset failed at {worker.stages[worker.stage_index][0]}')
            if worker.stages[worker.stage_index][0] == 'align':
                self.opening = float(command[0, 6])
                break
        else:
            raise RuntimeError('Pregrasp reset timed out')
        self.low.episode_steps.zero_()
        self.raw = self.cartesian.boundary_observation = self.low.get_observations()
        self.done = False
        self.source_steps = dict(keyboard=0, xbox=0)
        if self.intervention:
            self.intervention.reset()
        if self.warm_camera:
            for _ in range(8):
                self.camera.capture(self.sim, float(self.raw['physics_timestamp_s'][0]), force=True)
            self.warm_camera = False
        observation = self._observation(self.low._observation_row(self.raw, 0))
        if not observation['wrist'].any():
            raise RuntimeError('Wrist camera returned a black image after reset')
        return observation, dict(clearance_mm=CLEARANCE_MM, grid_id=GRID_ID)

    def _observation(self, obs):
        from PIL import Image

        frame = self.camera.capture(self.sim, float(obs['physics_timestamp_s']))[0]['rgb']
        # Centre crop to square before resizing for the pixel encoder.
        height, width = frame.shape[:2]
        margin = (width - height) // 2
        rgb = np.asarray(Image.fromarray(frame[:, margin:margin + height]).resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR))
        state = np.concatenate([obs[key].cpu().numpy() for key in
                                ('joint_position', 'joint_velocity', 'ee_pose_base', 'gripper_opening')])
        return dict(state=state[None], wrist=rgb[None].copy())

    def expert_action(self):
        command = self.expert.get_cartesian_actions(self.cartesian.period, observation=self.raw)
        action = command[0, :6].cpu().numpy() / ACTION_SCALE
        for segment in (action[:3], action[3:]):
            peak = float(np.max(np.abs(segment)))
            if peak:
                segment *= float(np.linalg.norm(segment)) / peak
        return np.clip(action, -1., 1.)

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
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError('Expected six finite action coordinates')
        source = 'scripted' if scripted else 'policy'
        if self.intervention and not scripted:
            device, override = self.intervention.read(self.cartesian.period)
            if device is not None:
                source, action = device, override
                self.source_steps[source] += 1
        action = np.clip(action, -1., 1.)
        delta = action.copy()
        for segment in (delta[:3], delta[3:]):
            magnitude = float(np.linalg.norm(segment))
            if magnitude:
                segment *= float(np.max(np.abs(segment))) / magnitude
        cartesian_action = np.r_[delta * ACTION_SCALE, self.opening].astype(np.float32)
        command = torch.as_tensor(cartesian_action[None],
                                  device=self.low.device, dtype=torch.float32)
        terminal = None

        def observe(dt, obs):
            nonlocal terminal
            if self.low.terminal_observations and terminal is None:
                terminal = self._observation(self.low.terminal_observations[0])
            if scripted:
                self.expert.observe(dt, observation=obs)

        self.raw, reward, terminated, truncated, low_info = self.cartesian.step(command, physics_observer=observe)
        terminated, truncated = bool(terminated[0]), bool(truncated[0])
        self.done = terminated or truncated
        observation = terminal if self.done else self._observation(self.low._observation_row(self.raw, 0))
        info = dict(success=bool(low_info['success'][0]), reason=low_info['reason'][0],
                    action_source=source, executed_action=action.copy(), cartesian_action=cartesian_action,
                    intervened=source in self.source_steps, clearance_mm=CLEARANCE_MM, grid_id=GRID_ID,
                    max_radial_violation_m=float(low_info['max_radial_violation_m'][0]),
                    max_bottom_penetration_m=float(low_info['max_bottom_penetration_m'][0]))
        # Upstream uses this key for the replay action and to route samples to its demo buffer.
        if info['intervened']:
            info['intervene_action'] = action.copy()
        if self.done:
            info['device_intervention_steps'] = dict(self.source_steps)
        return observation, float(reward[0]), terminated, truncated, info

    def close(self):
        if self.launcher is not None:
            from env_yam import close_simulation
            sim = getattr(self, 'sim', None)
            if sim is not None:
                # Lab 2.1's timeline STOP handler otherwise renders while paused
                # and waits for a GUI Play event during shutdown.
                sim._disable_app_control_on_stop_handle = True
            close_simulation(self.launcher.app)
            self.launcher = None
