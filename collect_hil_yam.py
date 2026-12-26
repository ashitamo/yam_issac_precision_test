"""Collect successful insertion-only demonstrations for HIL-SERL."""

import argparse
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
import time

import numpy as np
import env_config as cfg

from hil_yam_env import WRIST_RESOLUTIONS, YamInsertion


class CollectionPanel:
    def __init__(self, *, title='YAM Demo Collection', allow_manual_success=True):
        import omni.ui as ui

        self.paused = False
        self.reset_requested = False
        self.success_requested = False
        self.window = ui.Window(title, width=420, height=135)
        with self.window.frame:
            with ui.VStack(spacing=6):
                self.status = ui.Label('Preparing pregrasp...')
                with ui.HStack(spacing=6):
                    ui.Button('Reset episode', clicked_fn=self.request_reset)
                    if allow_manual_success:
                        ui.Button('Mark success', clicked_fn=self.request_success)
                    self.pause = ui.Button('Pause', clicked_fn=self.toggle_pause)

    def request_reset(self):
        self.success_requested = False
        self.reset_requested = True

    def request_success(self):
        self.reset_requested = False
        self.success_requested = True

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause.text = 'Resume' if self.paused else 'Pause'

    def wait_for_reset(self, env, on_idle=None):
        while not self.reset_requested and env.launcher.app.is_running():
            env.sim.render()
            if on_idle is not None:
                on_idle()
            time.sleep(.02)


class CollectionWristMonitor:
    def __init__(self, title='YAM Demo Wrist Camera'):
        import cv2

        self.cv2 = cv2
        self.title = title
        self.enabled = True
        self.window_sized = False
        self.cv2.namedWindow(self.title, self.cv2.WINDOW_NORMAL | self.cv2.WINDOW_KEEPRATIO)

    def show(self, wrist_rgb, *, completed=0, target=0, reset_info=None, info=None, observation=None):
        if not self.enabled:
            return
        cv2 = self.cv2
        try:
            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = -1
        if visible < 1:
            self.enabled = False
            return
        if wrist_rgb is not None:
            rgb = wrist_rgb if wrist_rgb.shape[1] >= 512 else cv2.resize(
                wrist_rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            font_scale = max(.65, rgb.shape[1] / 960)
            line_height = round(34 * font_scale)
            lines = [f'Saved {completed}/{target}']
            if reset_info:
                hx, hy = (v * 1000. for v in reset_info.get('hole_xy_offset_m', (0., 0.)))
                rx, ry = (v * 1000. for v in reset_info.get('reset_xy_offset_m', (0., 0.)))
                lines.append(f'Hole offset (mm) X {hx:+.2f}  Y {hy:+.2f} | Peg offset X {rx:+.2f}  Y {ry:+.2f}')
            if observation is not None and 'state' in observation:
                x, y, z = observation['state'][0, 12:15] * 1000.
                lines.append(f'TCP base (mm)  X {x:.2f}  Y {y:.2f}  Z {z:.2f}')
            if info and 'tip_depth_mm' in info:
                lifted_str = f' | Lifted {"yes" if info.get("was_lifted") else "no"}' if info.get('pick_and_insert') else ''
                lines.append(
                    f'Tip depth {info["tip_depth_mm"]:.1f}/{info.get("success_depth_mm", 5.0):g} mm | '
                    f'In hole {"yes" if info.get("held_inside") else "no"}{lifted_str}')
            frame = cv2.copyMakeBorder(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                       0, 8 + len(lines) * line_height, 0, 0,
                                       cv2.BORDER_CONSTANT, value=(22, 22, 22))
            if not self.window_sized:
                scale = min(1., 960 / frame.shape[1], 700 / frame.shape[0])
                cv2.resizeWindow(self.title, round(scale * frame.shape[1]), round(scale * frame.shape[0]))
                self.window_sized = True
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (12, rgb.shape[0] + round(.78 * line_height) + line_height * i),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            (80, 235, 255) if i == 0 else (240, 240, 240), 2, cv2.LINE_AA)
            cv2.imshow(self.title, frame)
        cv2.waitKey(1)

    def close(self):
        if self.enabled:
            try:
                self.cv2.destroyWindow(self.title)
            except self.cv2.error:
                pass
            self.enabled = False


def save_transitions(path, transitions):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
            temp = Path(stream.name)
            pickle.dump(transitions, stream)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('hil_serl_data/demos') / time.strftime('demo_%Y%m%d_%H%M%S.pkl'))
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--solver-profile', choices=('fast', 'reference'), default='fast')
    parser.add_argument('--reset-jitter', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--reset-jitter-mm', type=float, default=None,
                        help='Pregrasp peg/TCP XY randomization radius in mm (implies --reset-jitter if > 0)')
    parser.add_argument('--hole-jitter-mm', type=float, default=0.,
                        help='Workpiece/hole XY randomization radius in mm around nominal r08_c08')
    parser.add_argument('--pick-and-insert', action='store_true',
                        help='Start with open gripper above table peg; must grasp, lift, transfer, insert and release')
    parser.add_argument('--pick-peg-distance-mm', type=float, default=60.,
                        help='Distance in mm (-Y from hole) where the table peg starts in --pick-and-insert mode')
    parser.add_argument('--episode-timeout-s', type=float, default=None,
                        help='Episode time limit in simulated seconds (default: 40 s for --pick-and-insert, 20 s otherwise)')
    parser.add_argument('--firm-grip', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--workspace', action=argparse.BooleanOptionalAction, default=True,
                        help='Use the same TCP workspace limits as the training actor')
    parser.add_argument('--hd-wrist', action='store_true', help='Render wrist RGB at 640x360 before policy cropping')
    parser.add_argument('--wrist-resolution', choices=WRIST_RESOLUTIONS,
                        help='Wrist render resolution (legacy, hd, or 720p)')
    parser.add_argument('--wrist-crop', type=float, default=1., help='Fraction of the centered square wrist image')
    parser.add_argument('--no-wrist-monitor', action='store_true',
                        help='Disable the live CV2 wrist camera window during human collection')
    parser.add_argument('--max-translation-mm-s', type=float, help='Optional TCP translation speed limit (mm/s of simulation time)')
    parser.add_argument('--max-rotation-rad-s', type=float, help='Optional TCP angular speed limit (rad/s of simulation time)')
    parser.add_argument('--seed', type=int, help='Seed for the randomized reset sequence')
    parser.add_argument('--impedance', action=argparse.BooleanOptionalAction, default=False,
                        help='Enable TCP impedance control (default: position IK)')
    parser.add_argument('--impedance-profile', choices=('original', 'usb'), default='original')
    parser.add_argument('--human', action='store_true', help='Use Xbox or keyboard in the simulator window')
    parser.add_argument('--fixed-gripper', action='store_true', help='Collect six arm actions with the peg held closed')
    parser.add_argument('--policy-hz', type=int, choices=(10, 30), default=30)
    parser.add_argument('--near-start', action='store_true', help='Start the peg tip near the hole')
    args = parser.parse_args()
    if args.episodes < 1 or args.output.exists():
        parser.error('Use a positive episode count and a new output file')
    if not 0. < args.wrist_crop <= 1.:
        parser.error('--wrist-crop must be in (0, 1]')
    for limit in (args.max_translation_mm_s, args.max_rotation_rad_s):
        if limit is not None and (not np.isfinite(limit) or limit <= 0):
            parser.error('TCP speed limits must be finite and positive')
    if args.reset_jitter_mm is not None and (not np.isfinite(args.reset_jitter_mm) or args.reset_jitter_mm < 0.):
        parser.error('--reset-jitter-mm must be finite and nonnegative')
    if not np.isfinite(args.hole_jitter_mm) or args.hole_jitter_mm < 0.:
        parser.error('--hole-jitter-mm must be finite and nonnegative')
    if not np.isfinite(args.pick_peg_distance_mm) or args.pick_peg_distance_mm < 40.:
        parser.error('--pick-peg-distance-mm must be finite and at least 40 mm')
    if args.episode_timeout_s is not None and (not np.isfinite(args.episode_timeout_s) or args.episode_timeout_s <= 0.):
        parser.error('--episode-timeout-s must be finite and positive')
    if args.pick_and_insert and args.fixed_gripper:
        parser.error('--pick-and-insert requires an active gripper (cannot use --fixed-gripper)')
    print(f'[HIL] Demo file: {args.output.resolve()}', flush=True)
    print(f'[HIL] Arm control: {"TCP impedance" if args.impedance else "position IK"}', flush=True)
    release_10hz = args.policy_hz == 10 and not args.fixed_gripper
    if release_10hz and not args.human:
        parser.error('10 Hz release demonstrations require --human')
    env = YamInsertion(device=args.device, headless=not args.human, intervention=args.human, manual=args.human and not args.fixed_gripper, near_start=args.near_start,
                       policy_hz=args.policy_hz, learned_gripper=release_10hz,
                       solver_profile=args.solver_profile, impedance=args.impedance,
                       reset_jitter=args.reset_jitter, reset_jitter_mm=args.reset_jitter_mm,
                       hole_jitter_mm=args.hole_jitter_mm,
                       pick_and_insert=args.pick_and_insert,
                       pick_peg_distance_mm=args.pick_peg_distance_mm,
                       episode_timeout_s=args.episode_timeout_s,
                       impedance_profile=args.impedance_profile,
                       limit_workspace=args.workspace, firm_grip=args.firm_grip,
                       max_rotation_rad_s=args.max_rotation_rad_s,
                       max_translation_mm_s=args.max_translation_mm_s,
                       hd_wrist=args.hd_wrist,
                       wrist_resolution=args.wrist_resolution,
                       wrist_crop=args.wrist_crop,
                       diagnostics=args.output.with_name(args.output.stem + '_diagnostics'))
    monitor = CollectionWristMonitor() if (args.human and not args.no_wrist_monitor) else None
    try:
        panel = CollectionPanel(allow_manual_success=not release_10hz) if args.human else None
        collect(env, args, panel, monitor=monitor)
    finally:
        if monitor is not None:
            monitor.close()
        env.close()


def collect(env, args, panel, monitor=None):
    transitions = []
    completed = 0
    idle = np.zeros(env.action_space.shape, dtype=np.float32)
    seed = getattr(args, 'seed', None)
    while completed < args.episodes and env.launcher.app.is_running():
        if panel is not None:
            panel.reset_requested = False
            panel.success_requested = False
        attempt = []
        started = time.perf_counter()
        obs, reset_info = env.reset(seed=seed)
        seed = None
        if 'reset_xy_offset_m' in reset_info:
            x, y = (value * 1000. for value in reset_info['reset_xy_offset_m'])
            print(f'[HIL] Pregrasp offset: X {x:+.2f} mm, Y {y:+.2f} mm', flush=True)
        if 'hole_xy_offset_m' in reset_info and any(reset_info['hole_xy_offset_m']):
            hx, hy = (value * 1000. for value in reset_info['hole_xy_offset_m'])
            print(f'[HIL] Hole offset: X {hx:+.2f} mm, Y {hy:+.2f} mm', flush=True)
        print(f'[HIL] Pregrasp reset ready in {time.perf_counter() - started:.2f} s', flush=True)
        if monitor is not None:
            monitor.show(getattr(env, 'wrist_display_rgb', None), completed=completed,
                         target=args.episodes, reset_info=reset_info, observation=obs)
        if panel is not None:
            timeout_s = getattr(env, 'episode_timeout_s', None)
            if not isinstance(timeout_s, (int, float)):
                timeout_s = cfg.HIL_EPISODE_TIMEOUT_S
            panel.status.text = f'Saved {completed}/{args.episodes} | {timeout_s:g} s per episode'
            if getattr(args, 'fixed_gripper', False):
                print('[HIL] Ready. Fixed gripper; use PS2, Xbox or keyboard to move.', flush=True)
            else:
                print('[HIL] Ready. Keyboard: 9/3 up/down, 5 open, 0 close. Xbox: A/B open/close.',
                  flush=True)
        while env.launcher.app.is_running():
            if panel is not None and panel.reset_requested:
                break
            if panel is not None and panel.paused and not panel.success_requested:
                env.sim.render()
                if monitor is not None:
                    monitor.show(None)
                time.sleep(.02)
                continue
            if panel is not None:
                next_obs, reward, terminated, truncated, info = env.step(idle)
            else:
                next_obs, reward, terminated, truncated, info = env.step_expert()
            if panel is not None and panel.reset_requested:
                break
            if panel is not None and panel.success_requested:
                reward, terminated, truncated = 1., True, False
                info.update(success=True, reason='operator_success')
            assert env.observation_space.contains(next_obs)
            action = info['executed_action']
            if panel is not None and not getattr(args, 'fixed_gripper', False) and action.shape == (6,):
                jaw = 1. if info['cartesian_action'][6] > env.closed_opening + 1e-6 else -1.
                action = np.append(action, np.float32(jaw))
            attempt.append(dict(observations=obs, next_observations=next_obs,
                                actions=action, rewards=reward, masks=1.0 - terminated,
                                dones=terminated, infos=info))
            obs = next_obs
            if monitor is not None:
                monitor.show(getattr(env, 'wrist_display_rgb', None), completed=completed,
                             target=args.episodes, reset_info=reset_info, info=info, observation=obs)
            if not (terminated or truncated):
                continue
            if info['success']:
                transitions.extend(attempt)
                completed += 1
                if panel is not None:
                    save_transitions(args.output, transitions)
                print(f'Demo {completed}/{args.episodes} passed ({len(transitions)} total steps)', flush=True)
                status = f'Saved {completed}/{args.episodes}.'
            else:
                status = (f'Attempt failed: {info["reason"]}, '
                          f'radial violation {info["max_radial_violation_m"] * 1000:.3f} mm')
                print(status, flush=True)
                if 'release_inside' in info:
                    print(f"[HIL] At end: eligible={info['release_eligible']}, "
                          f"inside={info['release_inside']}, depth {info['tip_depth_mm']:.2f} mm, "
                          f"peg speed {info['peg_speed_m_s'] * 1000:.2f} mm/s, "
                          f"settled {info['release_settle_s']:.3f} s", flush=True)
                if panel is None:
                    raise RuntimeError(status)
            if panel is not None and completed < args.episodes:
                panel.status.text = f'{status} Click Reset episode.'
                if monitor is not None:
                    panel.wait_for_reset(env, on_idle=lambda: monitor.show(None))
                else:
                    panel.wait_for_reset(env)
            break
    if panel is None and completed == args.episodes:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('xb') as stream:
            pickle.dump(transitions, stream)


if __name__ == '__main__':
    main()
