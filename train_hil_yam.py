"""Run the pinned upstream HIL-SERL trainer with the YAM experiment."""

import argparse
from collections import deque
import json
from pathlib import Path
import pickle
import sys
from threading import Lock
import time
import traceback
from tempfile import mkdtemp
from types import ModuleType

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from hil_yam_env import action_units, gripper_switch_penalty, ram_transition, WRIST_RESOLUTIONS, YamInsertion
from collect_hil_yam import CollectionPanel


def estimate_action_q(model, obs, action):
    arm_q = model.forward_critic(obs, action[:6], rng=None, train=False).mean()
    if action.shape[0] == 7:
        jaw_q = model.forward_grasp_critic(obs, rng=None, train=False)
        return arm_q, jaw_q[..., action[6].astype('int32') + 1].mean()
    return arm_q, None


def estimate_action_q_with_uncertainty(model, obs, action):
    qs = model.forward_critic(obs, action[:6], rng=None, train=False).reshape(-1)
    arm_q = qs.mean()
    uncertainty = abs(qs[0] - qs[1]) if qs.shape[0] >= 2 else arm_q * 0.
    policy_std = None
    if hasattr(model, 'forward_policy'):
        dist = model.forward_policy(obs, rng=None, train=False)
        if hasattr(dist, 'stddev'):
            policy_std = dist.stddev().mean()
    if action.shape[0] == 7:
        jaw_q = model.forward_grasp_critic(obs, rng=None, train=False)
        return arm_q, jaw_q[..., action[6].astype('int32') + 1].mean(), uncertainty, policy_std
    return arm_q, None, uncertainty, policy_std


HUD_COLORS_BGR = {
    'green': (80, 230, 80),
    'yellow': (40, 210, 255),
    'red': (60, 60, 245),
    'neutral': (200, 200, 200),
}


def summarize_critic_guidance(policy_q, policy_u, *, human_q=None, human_u=None, jaw_q=None, policy_std=None):
    """Compute ΔQ = Q(s, a_human) - Q(s, a_policy), U = |Q1 - Q2|, Policy Std σ, and color-coded HUD status."""
    policy_q = float(policy_q)
    policy_u = float(policy_u)
    result = dict(policy_q=policy_q, policy_u=policy_u)
    if jaw_q is not None:
        result['jaw_q'] = float(jaw_q)
    if policy_std is not None:
        result['policy_std'] = float(policy_std)
    if human_q is not None:
        human_q = float(human_q)
        delta_q = human_q - policy_q
        if delta_q > .03:
            hint, status_label, status_level = 'Keep intervening', 'KEEP INTERVENING', 'red'
        elif delta_q < -.02:
            hint, status_label, status_level = 'Observe policy', 'OBSERVE POLICY', 'green'
        else:
            hint, status_label, status_level = 'Try hands-off', 'TRY HANDS-OFF', 'yellow'
        result.update(human_q=human_q, delta_q=delta_q, hint=hint,
                      status_label=status_label, status_level=status_level)
        if human_u is not None:
            result['human_u'] = float(human_u)
        q_line = f'Pol Q {policy_q:+.3f} | Hum Q {human_q:+.3f} | dQ {delta_q:+.3f}'
        u_line = f'U: pol {policy_u:.3f}'
        if human_u is not None:
            u_line += f' hum {float(human_u):.3f}'
        if policy_std is not None:
            u_line += f' | Std {float(policy_std):.3f}'
        if jaw_q is not None:
            u_line += f' | Jaw {float(jaw_q):+.2f}'
    else:
        if policy_u > .08:
            status_label, status_level = 'HIGH UNCERTAINTY', 'red'
        elif policy_u > .03:
            status_label, status_level = 'WATCH CLOSELY', 'yellow'
        else:
            status_label, status_level = 'POLICY CONFIDENT', 'green'
        result.update(status_label=status_label, status_level=status_level)
        q_line = f'Pol Q {policy_q:+.3f}' + (f' | Jaw Q {float(jaw_q):+.3f}' if jaw_q is not None else '')
        u_line = f'U |Q1-Q2|: {policy_u:.3f}' + (f' | Std {float(policy_std):.3f}' if policy_std is not None else '')
    result['q_line'] = q_line
    result['u_line'] = u_line
    result['hud_lines'] = [status_label, q_line, u_line]
    return result


class WristMonitor:
    def __init__(self, path):
        import cv2

        self.cv2 = cv2
        self.path = path
        self.title = 'YAM Wrist Monitor'
        self.metrics = {}
        self.next_read = 0.
        self.enabled = True
        self.live_guidance = None
        self.rolling_summary = ''
        self.window_sized = False
        self.cv2.namedWindow(self.title, self.cv2.WINDOW_NORMAL | self.cv2.WINDOW_KEEPRATIO)

    def _draw_top_left_hud(self, frame, img_h, img_w, font_scale):
        cv2 = self.cv2
        guidance = self.live_guidance
        if guidance is None:
            level = 'neutral'
            hud_lines = ['WAITING FOR CRITIC...', 'Pol Q --', 'U |Q1-Q2|: --']
        else:
            level = guidance['status_level']
            hud_lines = guidance['hud_lines']
        accent = HUD_COLORS_BGR.get(level, HUD_COLORS_BGR['neutral'])
        header_scale = font_scale * 1.05
        body_scale = font_scale * 0.85
        pad_x, pad_y = 14, 10
        row_h = round(32 * font_scale)
        widths = [
            cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, header_scale if i == 0 else body_scale, 2)[0][0]
            for i, line in enumerate(hud_lines)
        ]
        box_w = min(img_w - 24, max(widths) + pad_x * 2 + 12)
        box_h = min(img_h - 24, pad_y * 2 + row_h * len(hud_lines))
        x0, y0 = 12, 12
        x1, y1 = x0 + box_w, y0 + box_h
        roi = frame[y0:y1, x0:x1]
        bg = np.full_like(roi, (18, 18, 18))
        cv2.addWeighted(bg, 0.74, roi, 0.26, 0, roi)
        cv2.rectangle(frame, (x0, y0), (x1, y1), accent, 2, cv2.LINE_AA)
        cv2.rectangle(frame, (x0, y0), (x0 + 6, y1), accent, -1)
        for i, line in enumerate(hud_lines):
            y = y0 + pad_y + round(0.76 * row_h) + i * row_h
            scale = header_scale if i == 0 else body_scale
            color = accent if i == 0 else (242, 242, 242)
            cv2.putText(frame, line, (x0 + pad_x + 4, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 2, cv2.LINE_AA)

    def show(self, wrist_rgb, counts, info=None, *, observation=None):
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
            now = time.monotonic()
            if now >= self.next_read:
                self.next_read = now + 1.
                try:
                    self.metrics = json.loads(self.path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    pass
            rgb = wrist_rgb if wrist_rgb.shape[1] >= 512 else cv2.resize(
                wrist_rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            font_scale = max(.65, rgb.shape[1] / 960)
            line_height = round(34 * font_scale)
            frame = cv2.copyMakeBorder(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0, 8 + 9 * line_height, 0, 0,
                                       cv2.BORDER_CONSTANT, value=(22, 22, 22))
            self._draw_top_left_hud(frame, rgb.shape[0], rgb.shape[1], font_scale)
            if not self.window_sized:
                scale = min(1., 960 / frame.shape[1], 700 / frame.shape[0])
                cv2.resizeWindow(self.title, round(scale * frame.shape[1]), round(scale * frame.shape[0]))
                self.window_sized = True
            metrics = self.metrics
            source = info["action_source"] if info else "policy"
            controller = f"Human ({source})" if source in ("keyboard", "ps2", "xbox") else source.title()
            pose = observation["state"][0, 12:19]
            x, y, z = pose[:3] * 1000
            rx, ry, rz = Rotation.from_quat(pose[3:]).as_euler("xyz", degrees=True)
            lines = [
                f"Controller: {controller}",
                f"TCP base (mm)  X {x:.2f}  Y {y:.2f}  Z {z:.2f}",
                f"TCP base (deg)  Rx {rx:+.1f}  Ry {ry:+.1f}  Rz {rz:+.1f}",
                f'Success {counts["success"]}  Failed {counts["failed"]}  Reset {counts["reset"]}',
                self.rolling_summary or 'Last 20 | Auto -- | Intv -- | Cycle --',
                f'Buffer slots | online {metrics.get("online", "--")}  demo {metrics.get("demo", "--")}',
                f'Learner step {metrics.get("step", "--")} | Batch Q {metrics.get("predicted_qs", "--")}',
                f'Loss | critic {metrics.get("critic_loss", "--")}  actor {metrics.get("actor_loss", "--")}',
                f'Gripper Q {metrics.get("predicted_grasp_qs", "--")}  loss {metrics.get("grasp_critic_loss", "--")}',
            ]
            if info and 'peg_slip_mm' in info:
                lines[-1] = f'Tip depth {info["tip_depth_mm"]:.1f}/{info["success_depth_mm"]:g} mm | In hole {"yes" if info["held_inside"] else "no"} | Slip {info["peg_slip_mm"]:.1f} mm'
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (12, rgb.shape[0] + round(.78 * line_height) + line_height * i),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (80, 235, 255) if i == 0 else (240, 240, 240), 2, cv2.LINE_AA)
            cv2.imshow(self.title, frame)
        cv2.waitKey(1)


class ActorLog(gym.Wrapper):
    def __init__(self, env, stream, *, evaluation, panel=None, monitor=None):
        super().__init__(env)
        self.stream = stream
        self.evaluation = evaluation
        self.episode = 0
        self.panel = panel
        self.monitor = monitor
        self.counts = dict(success=0, failed=0, reset=0)
        self.recent_episodes = deque(maxlen=20)
        self.ep_intervened_steps = 0
        self.score_action = None
        self.next_q = 0.

    def reset(self, **kwargs):
        if self.panel is not None:
            self.panel.reset_requested = False
            self.panel.success_requested = False
            self.panel.status.text = 'Policy | 7/1 roll, T/Y pitch, G/H yaw'
        self.episode += 1
        self.tick = 0
        self.ep_intervened_steps = 0
        obs, info = self.env.reset(**kwargs)
        self.previous_obs = obs
        if self.monitor is not None:
            self.monitor.live_guidance = None
            self.monitor.show(self.env.wrist_display_rgb, self.counts, observation=obs)
        return obs, info

    def step(self, action):
        if self.panel is not None:
            while self.panel.paused and not (self.panel.reset_requested or self.panel.success_requested):
                if not self.env.launcher.app.is_running():
                    raise InterruptedError('Simulator window closed')
                self.env.sim.render()
                if self.monitor is not None:
                    self.monitor.show(None, self.counts)
                time.sleep(.02)
        if self.panel is not None and self.panel.success_requested:
            action = np.zeros(self.action_space.shape, dtype=self.action_space.dtype)
        policy_action = np.asarray(action, dtype=np.float32)
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.panel is not None:
            if self.panel.success_requested:
                reward, terminated, truncated = 1., True, False
                info.update(success=True, reason='operator_success', intervened=True)
                info['intervene_action'] = info['executed_action'].copy()
            elif self.panel.reset_requested and not (terminated or truncated):
                reward, terminated = 0., True
                info.update(success=False, reason='operator_reset')
            rotation = info['executed_action'][3:6]
            source = info['action_source']
            label = 'Policy | 7/1 roll, T/Y pitch, G/H yaw'
            if info['reason'] == 'operator_success':
                label = 'Success marked by operator'
            elif info['intervened']:
                label = f'Human ({source}) | roll {rotation[0]:+.2f} pitch {rotation[1]:+.2f} yaw {rotation[2]:+.2f}'
            if self.panel.status.text != label:
                self.panel.status.text = label
        self.last_executed_action = info['executed_action']
        if info.get('intervened'):
            self.ep_intervened_steps += 1
        guidance = None
        if self.monitor is not None:
            now = time.monotonic()
            if self.monitor.enabled and self.score_action is not None and now >= self.next_q:
                self.next_q = now + .5
                pol_q, pol_jaw_q, pol_u, pol_std = self.score_action(self.previous_obs, policy_action)
                if info['intervened']:
                    hum_q, hum_jaw_q, hum_u, _ = self.score_action(self.previous_obs, self.last_executed_action)
                    guidance = summarize_critic_guidance(pol_q, pol_u, human_q=hum_q, human_u=hum_u,
                                                         jaw_q=hum_jaw_q, policy_std=pol_std)
                else:
                    guidance = summarize_critic_guidance(pol_q, pol_u, jaw_q=pol_jaw_q, policy_std=pol_std)
                self.monitor.live_guidance = guidance
        row = dict(info, episode=self.episode, step=self.tick, reward=reward,
                   terminated=terminated, truncated=truncated)
        if guidance is not None:
            for key in ('policy_q', 'policy_u', 'policy_std', 'human_q', 'human_u', 'delta_q', 'jaw_q', 'hint'):
                if key in guidance:
                    row[f'live_{key}'] = guidance[key]
        for key in ('executed_action', 'cartesian_action', 'intervene_action'):
            if key in row:
                row[key] = row[key].tolist()
        self.stream.write(json.dumps(row) + '\n')
        self.tick += 1
        if terminated or truncated:
            result = 'reset' if info['reason'] == 'operator_reset' else ('success' if info['success'] else 'failed')
            self.counts[result] += 1
            if info['reason'] != 'operator_reset':
                intv_rate = self.ep_intervened_steps / max(1, self.tick)
                self.recent_episodes.append((bool(info['success']), self.ep_intervened_steps == 0, intv_rate, self.tick))
                if self.monitor is not None:
                    n = len(self.recent_episodes)
                    auto_eps = [ok for ok, is_auto, _, _ in self.recent_episodes if is_auto]
                    avg_intv = 100. * sum(r for _, _, r, _ in self.recent_episodes) / n
                    avg_cycle = sum(t for _, _, _, t in self.recent_episodes) / n
                    auto_txt = f'{sum(auto_eps)}/{len(auto_eps)}' if auto_eps else '0/0'
                    self.monitor.rolling_summary = (
                        f'Last {n} | Auto {auto_txt} | Intv {avg_intv:.1f}% | Cycle {avg_cycle:.0f} steps')
            self.stream.flush()
        if self.monitor is not None:
            self.monitor.show(self.env.wrist_display_rgb, self.counts, info, observation=obs)
        self.previous_obs = obs
        # At this upstream revision the evaluation loop exits only on terminated.
        return obs, reward, terminated or (self.evaluation and truncated), truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--hil-repo', type=Path, required=True)
    parser.add_argument('--hil-device', default='cpu')
    parser.add_argument('--hil-require-gpu', action='store_true',
                        help='Require a JAX GPU instead of silently running on CPU')
    parser.add_argument('--hil-firm-grip', action=argparse.BooleanOptionalAction, default=None,
                        help='Use firmer finger drives (default on for fixed-gripper training)')
    parser.add_argument('--hil-workspace', action=argparse.BooleanOptionalAction, default=True,
                        help='Limit TCP position and rotation around each pregrasp pose')
    parser.add_argument('--hil-solver-profile', choices=('fast', 'reference'), default='fast')
    parser.add_argument('--hil-impedance', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--hil-impedance-profile', choices=('original', 'usb'), default='original')
    parser.add_argument('--hil-reset-jitter', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--hil-reset-jitter-mm', type=float, default=None,
                        help='Pregrasp peg/TCP XY randomization radius in mm (implies --hil-reset-jitter if > 0)')
    parser.add_argument('--hil-hole-jitter-mm', type=float, default=0.,
                        help='Workpiece/hole XY randomization radius in mm around nominal r08_c08')
    parser.add_argument('--hil-pick-and-insert', action='store_true',
                        help='Start with open gripper above table peg; must grasp, lift, transfer, insert and release')
    parser.add_argument('--hil-pick-peg-distance-mm', type=float, default=60.,
                        help='Distance in mm (-Y from hole) where the table peg starts in --hil-pick-and-insert mode')
    parser.add_argument('--hil-episode-timeout-s', type=float, default=None,
                        help='Episode time limit in simulated seconds (default: 40 s for --hil-pick-and-insert, 20 s otherwise)')
    parser.add_argument('--hil-learned-gripper', action='store_true')
    parser.add_argument('--hil-port', type=int, default=5588,
                        help='Trainer request port; the next port is used for broadcasts')
    parser.add_argument('--hil-headless', action='store_true')
    parser.add_argument('--hil-no-intervention', action='store_true')
    parser.add_argument('--hil-evaluation-actor', action='store_true',
                        help='Receive live weights and report metrics without uploading transitions')
    parser.add_argument('--hil-replay-capacity', type=int, default=20000,
                        help='Replay storage slots per buffer (two slots per transition)')
    parser.add_argument('--hil-discount', type=float, default=None, help='Override the SAC discount factor')
    parser.add_argument('--hil-bc-steps', type=int, default=0,
                        help='Supervised actor updates on --demo_path before starting SAC')
    parser.add_argument('--hil-no-wrist-monitor', action='store_true')
    parser.add_argument('--hil-hd-wrist', action='store_true')
    parser.add_argument('--hil-wrist-resolution', choices=WRIST_RESOLUTIONS,
                        help='Wrist render resolution (default: 720p, or hd with --hil-hd-wrist)')
    parser.add_argument('--hil-wrist-crop', type=float, default=1., help='Fraction of the centered square wrist image')
    parser.add_argument('--hil-eval-checkpoint', type=Path,
                        help='Evaluate one checkpoint_N directory, with deterministic actions and no intervention')
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument('--hil-eval-hold-gripper', action='store_true',
                          help='Evaluate autonomous arm motion with the jaw commanded closed')
    controls.add_argument('--hil-eval-open-only', action='store_true',
                          help='Evaluate reset geometry with zero arm action and an open jaw')
    parser.add_argument('--hil-near-start', action='store_true',
                        help='Start each rollout with the peg tip about 20 mm above the hole')
    parser.add_argument('--hil-eval-near-start', action='store_true',
                        help='Lower the randomized pregrasp by 49.5 mm for a paired checkpoint evaluation')
    parser.add_argument('--hil-eval-approach-q', action='store_true',
                        help='Compare critic scores along a scripted approach without opening the gripper')
    parser.add_argument('--hil-human-speed', type=float, default=1.,
                        help='Scale keyboard and Xbox Z movement during interactive training')
    parser.add_argument('--hil-max-translation-mm-s', type=float, help='Optional TCP translation speed limit (mm/s of simulation time)')
    parser.add_argument('--hil-max-rotation-rad-s', type=float, help='Optional TCP angular speed limit (rad/s of simulation time)')
    parser.add_argument('--hil-eval-sample-actions', action=argparse.BooleanOptionalAction, default=True,
                        help='Sample SAC actions during fixed checkpoint evaluation (default)')
    parser.add_argument('--hil-policy-hz', type=int, choices=(10, 30), default=30,
                        help='Simulated policy rate for training and evaluation')
    parser.add_argument('--hil-control-hz', type=float, default=15.,
                        help='Maximum wall-clock control steps per second during interactive training')
    parser.add_argument('--hil-max-steps', type=int)
    parser.add_argument('--hil-replay-from', type=Path, action='append', default=[],
                        help='Seed learner replay from a prior actor_buffer directory (repeatable, oldest first)')
    parser.add_argument('--hil-checkpoint-period', type=int,
                        help='Learner iterations between checkpoints')
    parser.add_argument('--hil-batch-size', type=int, help='Total batch size, split evenly between online and demo replay')
    parser.add_argument('--hil-output', type=Path, default=Path('hil_serl_data/runs/default/actor'))
    args, trainer_args = parser.parse_known_args()
    if args.hil_bc_steps < 0 or (args.hil_bc_steps and
                                ('--learner' not in trainer_args or args.hil_learned_gripper)):
        parser.error('--hil-bc-steps requires the fixed-gripper learner and a nonnegative count')
    if args.hil_evaluation_actor and ('--actor' not in trainer_args or args.hil_eval_checkpoint):
        parser.error('--hil-evaluation-actor requires a live --actor')
    if args.hil_replay_capacity < 2:
        parser.error('--hil-replay-capacity must be at least 2')
    if args.hil_discount is not None and not 0 < args.hil_discount <= 1:
        parser.error('--hil-discount must be in (0, 1]')
    if not 0. < args.hil_wrist_crop <= 1.:
        parser.error('--hil-wrist-crop must be in (0, 1]')
    if args.hil_eval_approach_q and not args.hil_eval_checkpoint:
        parser.error('--hil-eval-approach-q requires --hil-eval-checkpoint')
    if args.hil_eval_hold_gripper or args.hil_eval_open_only:
        if not args.hil_eval_checkpoint or not args.hil_learned_gripper or args.hil_eval_approach_q:
            parser.error('Jaw controls require a seven-dimensional checkpoint rollout')
    if args.hil_reset_jitter_mm is not None and (not np.isfinite(args.hil_reset_jitter_mm) or args.hil_reset_jitter_mm < 0.):
        parser.error('--hil-reset-jitter-mm must be finite and nonnegative')
    if not np.isfinite(args.hil_hole_jitter_mm) or args.hil_hole_jitter_mm < 0.:
        parser.error('--hil-hole-jitter-mm must be finite and nonnegative')
    if not np.isfinite(args.hil_pick_peg_distance_mm) or args.hil_pick_peg_distance_mm < 40.:
        parser.error('--hil-pick-peg-distance-mm must be finite and at least 40 mm')
    if args.hil_episode_timeout_s is not None and (not np.isfinite(args.hil_episode_timeout_s) or args.hil_episode_timeout_s <= 0.):
        parser.error('--hil-episode-timeout-s must be finite and positive')
    if args.hil_pick_and_insert and not args.hil_learned_gripper:
        parser.error('--hil-pick-and-insert requires --hil-learned-gripper')
    if args.hil_eval_near_start and (not (args.hil_reset_jitter or (args.hil_reset_jitter_mm or 0.) > 0.)
                                     or not args.hil_eval_checkpoint or args.hil_eval_approach_q):
        parser.error('--hil-eval-near-start requires a randomized checkpoint rollout')
    if args.hil_eval_checkpoint and (not args.hil_eval_checkpoint.name.startswith('checkpoint_')
                                     or not args.hil_eval_checkpoint.name[11:].isdigit()
                                     or not args.hil_eval_checkpoint.exists()):
        parser.error('--hil-eval-checkpoint requires an existing checkpoint_N path')
    if not np.isfinite(args.hil_human_speed) or not 0. < args.hil_human_speed <= 5.:
        parser.error('--hil-human-speed must be in (0, 5]')
    for limit in (args.hil_max_translation_mm_s, args.hil_max_rotation_rad_s):
        if limit is not None and (not np.isfinite(limit) or limit <= 0):
            parser.error('TCP speed limits must be finite and positive')
    if not np.isfinite(args.hil_control_hz) or not 0. < args.hil_control_hz <= 30.:
        parser.error('--hil-control-hz must be in (0, 30]')
    if not 1 <= args.hil_port < 65535:
        parser.error('--hil-port must be between 1 and 65534')
    if args.hil_max_steps is not None and args.hil_max_steps < 1:
        parser.error('--hil-max-steps must be positive')
    if args.hil_checkpoint_period is not None and args.hil_checkpoint_period < 1:
        parser.error('--hil-checkpoint-period must be positive')
    for replay_dir in args.hil_replay_from:
        if not any((replay_dir / 'buffer').glob('transitions_*.pkl')):
            parser.error(f'--hil-replay-from has no saved online transitions in {replay_dir}')
    if args.hil_batch_size is not None and (args.hil_batch_size < 2 or args.hil_batch_size % 2):
        parser.error('--hil-batch-size must be a positive even number')
    examples = args.hil_repo.resolve() / 'examples'
    if not (examples / 'train_rlpd.py').is_file():
        parser.error('Pass a local checkout of rail-berkeley/hil-serl')
    sys.path.insert(0, str(examples.parent / 'serl_launcher'))
    sys.path.insert(0, str(examples))
    if not args.hil_eval_checkpoint and not any(arg.split('=')[0] == '--checkpoint_path' for arg in trainer_args):
        if '--actor' in trainer_args or '--learner' in trainer_args:
            name = 'actor_buffer' if '--actor' in trainer_args else 'checkpoints'
            trainer_args.extend(['--checkpoint_path', str(Path('hil_serl_data/runs/default') / name)])
    sys.argv[1:] = [*trainer_args, '--exp_name=yam_insertion']

    from experiments.config import DefaultTrainingConfig

    resources = []
    actor_log = None
    actor_output = args.hil_output

    def metrics_path():
        checkpoint = train_rlpd.FLAGS.checkpoint_path
        return (Path(checkpoint).parent if checkpoint else Path('hil_serl_data/runs/default')) / f'hil_metrics_{args.hil_port}.json'

    class YamTrainingConfig(DefaultTrainingConfig):
        setup_mode = 'single-arm-learned-gripper' if args.hil_learned_gripper else 'single-arm-fixed-gripper'
        image_keys = ['wrist']
        replay_buffer_capacity = args.hil_replay_capacity
        discount = DefaultTrainingConfig.discount if args.hil_discount is None else args.hil_discount
        buffer_period = 1000
        checkpoint_period = args.hil_checkpoint_period or 5000
        max_steps = args.hil_max_steps or DefaultTrainingConfig.max_steps
        batch_size = args.hil_batch_size or DefaultTrainingConfig.batch_size
        training_starts = 2 * DefaultTrainingConfig.training_starts

        def get_environment(self, fake_env=False, save_video=False, classifier=False):
            nonlocal actor_log, actor_output
            if fake_env:
                return YamInsertion(fake=True, learned_gripper=args.hil_learned_gripper)
            if save_video:
                raise ValueError('The YAM experiment does not implement upstream --save_video')
            evaluation = bool(args.hil_eval_checkpoint or train_rlpd.FLAGS.eval_checkpoint_step)
            if args.hil_eval_checkpoint and train_rlpd.FLAGS.checkpoint_path:
                raise ValueError('Use only --hil-eval-checkpoint for deterministic evaluation')
            learner_metrics = metrics_path()
            intervention = not (args.hil_no_intervention or args.hil_evaluation_actor
                                or evaluation or args.hil_headless)
            actor_output.mkdir(parents=True, exist_ok=True)
            try:
                stream = (actor_output / 'actions.jsonl').open('x', encoding='utf-8')
            except FileExistsError:
                actor_output = Path(mkdtemp(prefix='session_', dir=actor_output))
                stream = (actor_output / 'actions.jsonl').open('x', encoding='utf-8')
            checkpoint = train_rlpd.FLAGS.checkpoint_path
            if not evaluation and checkpoint and Path(checkpoint).exists():
                old = Path(checkpoint)
                # Actor buffer dumps contain transitions, not a learner checkpoint.
                # Use a fresh sibling so upstream does not try to restore a model from a dump.
                session = Path(mkdtemp(prefix=f'{old.name}_', dir=old.parent))
                train_rlpd.FLAGS.checkpoint_path = str(session / 'rollout')
            print(f'[HIL] Actor logs: {actor_output}', flush=True)
            resources.append(stream.close)
            env = YamInsertion(device=args.hil_device, headless=args.hil_headless, intervention=intervention,
                               limit_workspace=args.hil_workspace, firm_grip=args.hil_firm_grip,
                               solver_profile=args.hil_solver_profile, impedance=args.hil_impedance,
                               impedance_profile=args.hil_impedance_profile,
                               reset_jitter=args.hil_reset_jitter,
                               reset_jitter_mm=args.hil_reset_jitter_mm,
                               hole_jitter_mm=args.hil_hole_jitter_mm,
                               pick_and_insert=args.hil_pick_and_insert,
                               pick_peg_distance_mm=args.hil_pick_peg_distance_mm,
                               episode_timeout_s=args.hil_episode_timeout_s,
                               near_start=args.hil_near_start or args.hil_eval_near_start,
                               learned_gripper=args.hil_learned_gripper,
                               max_translation_mm_s=args.hil_max_translation_mm_s,
                               max_rotation_rad_s=args.hil_max_rotation_rad_s,
                               hd_wrist=args.hil_hd_wrist,
                               wrist_resolution=args.hil_wrist_resolution or ('hd' if args.hil_hd_wrist else '720p'),
                               wrist_crop=args.hil_wrist_crop,
                               policy_hz=args.hil_policy_hz,
                               diagnostics=actor_output / 'reset_diagnostics')
            resources.append(env.close)
            if intervention:
                env.human_speed = args.hil_human_speed
                env.control_wall_period = 1. / args.hil_control_hz
            panel = (CollectionPanel(title='YAM Training Controls',
                                     allow_manual_success=not (args.hil_policy_hz == 10 and args.hil_learned_gripper))
                     if intervention else None)
            monitor = None if args.hil_headless or args.hil_no_wrist_monitor else WristMonitor(learner_metrics)
            actor_log = ActorLog(env, stream, evaluation=evaluation, panel=panel, monitor=monitor)
            return actor_log

    # Supply only this experiment registry so simulator actors need no Franka hardware dependencies.
    mappings = ModuleType('experiments.mappings')
    mappings.CONFIG_MAPPING = {'yam_insertion': YamTrainingConfig}
    sys.modules[mappings.__name__] = mappings
    import train_rlpd
    backend = train_rlpd.jax.default_backend()
    if args.hil_require_gpu and backend != 'gpu':
        parser.error(f'JAX GPU requested, but the active backend is {backend}')
    print(f'[HIL] JAX backend: {backend}; devices: {train_rlpd.jax.devices()}', flush=True)
    upstream_client = train_rlpd.TrainerClient

    class ResumingTrainerClient(upstream_client):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            for name, store in self.data_stores_map.items():
                last_id = self.get_server_last_update_id(name)
                if last_id is None:
                    raise RuntimeError(f'Could not read learner replay sequence for {name}')
                store.latest_seq_id = last_id

    train_rlpd.TrainerClient = ResumingTrainerClient
    make_trainer_config = train_rlpd.make_trainer_config
    train_rlpd.make_trainer_config = lambda: make_trainer_config(
        port_number=args.hil_port, broadcast_port=args.hil_port + 1)
    from serl_launcher.data.data_store import MemoryEfficientReplayBuffer, MemoryEfficientReplayBufferDataStore

    class IndependentTransitionStore(MemoryEfficientReplayBufferDataStore):
        def insert(self, transition):
            transition = ram_transition(transition, args.hil_max_translation_mm_s, args.hil_max_rotation_rad_s,
                                        policy_hz=args.hil_policy_hz)
            expected = (7,) if args.hil_learned_gripper else (6,)
            if transition['actions'].shape != expected:
                raise ValueError(f'Expected demonstration actions with shape {expected}; check --hil-learned-gripper')
            if args.hil_learned_gripper:
                if args.hil_policy_hz == 10:
                    opening_m = transition['observations']['state'][0, -1]
                    penalty = gripper_switch_penalty(opening_m, transition['actions'][-1])
                    transition = dict(transition, grasp_penalty=penalty)
                elif 'grasp_penalty' not in transition:
                    transition = dict(transition, grasp_penalty=0.)
            # Intervention samples and timeouts can interrupt image continuity.
            # Store both images without changing the terminal flag or bootstrap mask.
            with self._lock:
                self._first = True
                MemoryEfficientReplayBuffer.insert(self, transition)

    train_rlpd.MemoryEfficientReplayBufferDataStore = IndependentTransitionStore

    upstream_actor = train_rlpd.actor
    upstream_learner = train_rlpd.learner

    def actor(agent, data_store, intvn_data_store, env, sampling_rng):
        if args.hil_eval_checkpoint:
            return evaluate(agent, env, sampling_rng)

        if actor_log.monitor is not None:
            jax = train_rlpd.jax

            score = jax.jit(estimate_action_q_with_uncertainty)

            class ScoredAgent:
                def __init__(self, model):
                    self.model = model

                def __getattr__(self, name):
                    return getattr(self.model, name)

                def replace(self, **kwargs):
                    return ScoredAgent(self.model.replace(**kwargs))

                def sample_actions(self, *values, **kwargs):
                    actor_log.score_action = lambda obs, action: jax.device_get(score(self.model, obs, action))
                    return self.model.sample_actions(*values, **kwargs)

            agent = ScoredAgent(agent)
        insert = data_store.insert

        def insert_executed_action(transition):
            transition['action_units'] = action_units(args.hil_max_translation_mm_s, args.hil_max_rotation_rad_s,
                                                      policy_hz=args.hil_policy_hz)
            transition['actions'] = actor_log.last_executed_action.copy()
            if not args.hil_evaluation_actor:
                return insert(transition)

        data_store.insert = insert_executed_action
        return upstream_actor(agent, data_store, intvn_data_store, env, sampling_rng)

    def evaluate(agent, env, rng):
        path = args.hil_eval_checkpoint.resolve()
        step = int(path.name.removeprefix('checkpoint_'))
        restored = train_rlpd.checkpoints.restore_checkpoint(str(path.parent), agent.state, step=step)
        agent = agent.replace(state=restored)
        jax = train_rlpd.jax
        trials = train_rlpd.FLAGS.eval_n_trajs or 20
        seed = train_rlpd.FLAGS.seed
        if args.hil_eval_approach_q:
            score = jax.jit(estimate_action_q_with_uncertainty)
            with (actor_output / 'approach_q.jsonl').open('x', encoding='utf-8') as report:
                for index in range(trials):
                    obs, _ = env.reset(seed=seed + index, options={'reset_physics': index > 0})
                    for tick in range(50):
                        tip = actor_log.env.insertion_geometry()['tip_offset_m']
                        delta = np.array([0., 0., .008]) - tip
                        distance = float(np.linalg.norm(delta))
                        if not np.isfinite(distance) or distance == 0.:
                            break
                        toward = np.zeros(env.action_space.shape, dtype=np.float32)
                        toward[:3] = .35 * delta / distance
                        hold = np.zeros_like(toward)
                        row = dict(seed=seed + index, step=tick, tip_offset_mm=(tip * 1000).tolist(),
                                   standoff_error_mm=distance * 1000)
                        for label, move in (('toward', toward), ('hold', hold), ('away', -toward)):
                            row[label] = float(score(agent, obs, move)[0])
                        report.write(json.dumps(row) + '\n')
                        report.flush()
                        if distance <= .003:
                            break
                        obs, _, terminated, truncated, _ = env.step(toward)
                        if terminated or truncated:
                            break
            return
        report_path = actor_output / 'evaluation.jsonl'
        totals = dict(near_hole=0, inserted_28mm=0, opened=0, success=0)
        with report_path.open('x', encoding='utf-8') as report:
            for index in range(trials):
                obs, reset_info = env.reset(seed=seed + index, options={'reset_physics': index > 0})
                result = dict(seed=seed + index, near_hole=False, inserted_28mm=False, opened=False,
                              commanded_open=False, max_depth_mm=0.,
                              min_rim_distance_mm=None)
                result.update(start_height_mm=reset_info['start_height_mm'], first_open_tip_mm=None,
                              first_rim_xy_mm=None, inserted_25mm=False)
                for tick in range(1, 10001):
                    rng, key = jax.random.split(rng)
                    action = np.asarray(jax.device_get(agent.sample_actions(
                        observations=jax.device_put(obs), argmax=not args.hil_eval_sample_actions, seed=key)))
                    if args.hil_eval_open_only:
                        action = np.zeros_like(action)
                        action[6] = 1.
                    if args.hil_learned_gripper and action[6] > .5 and result['first_open_tip_mm'] is None:
                        result['first_open_tip_mm'] = (actor_log.env.insertion_geometry()['tip_offset_m'] * 1000).tolist()
                    if args.hil_eval_hold_gripper:
                        action = action.copy()
                        action[6] = -1.
                    obs, _, terminated, truncated, info = env.step(action)
                    geometry = actor_log.env.insertion_geometry()
                    tip = geometry['tip_offset_m']
                    escaped = not np.isfinite(tip).all() or tip[2] < -.15 or np.linalg.norm(tip) > 1.
                    if not escaped:
                        distance = 1000 * float(np.linalg.norm(tip))
                        prior = result['min_rim_distance_mm']
                        result['min_rim_distance_mm'] = distance if prior is None else min(prior, distance)
                        result['near_hole'] |= bool(np.linalg.norm(tip[:2]) <= .002 and abs(tip[2]) <= .003)
                    if not escaped and tip[2] <= .003 and result['first_rim_xy_mm'] is None:
                        result['first_rim_xy_mm'] = float(np.linalg.norm(tip[:2]) * 1000)
                    if 'success_depth_mm' in info:
                        result['reached_target_depth'] = (result.get('reached_target_depth', False)
                            or info['inserted_depth_mm'] >= info['success_depth_mm'] or info['reason'] == 'success')
                        result['target_depth_mm'] = info['success_depth_mm']
                    result['inserted_25mm'] |= bool(geometry['geometry_inside'] and geometry['depth'] >= .025)
                    result['inserted_28mm'] |= bool(geometry['geometry_inside'] and geometry['depth'] >= .028)
                    result['opened'] |= float(actor_log.env.raw['gripper_opening'][0, 0]) >= .0595
                    if args.hil_learned_gripper:
                        result['commanded_open'] |= bool(info['executed_action'][6] > 0)
                    if geometry['geometry_inside']:
                        result['max_depth_mm'] = max(result['max_depth_mm'], 1000 * geometry['depth'])
                    if terminated or truncated or escaped:
                        result.update(success=bool(info['success'] and not escaped),
                                      reason='peg_outside_workspace' if escaped else info['reason'], steps=tick,
                                      reset_xy_offset_m=reset_info.get('reset_xy_offset_m'),
                                      hole_xy_offset_m=reset_info.get('hole_xy_offset_m'))
                        report.write(json.dumps(result) + '\n')
                        report.flush()
                        print(json.dumps(result), flush=True)
                        for name in totals:
                            totals[name] += int(result[name])
                        break
                else:
                    raise RuntimeError('Evaluation exceeded its step limit without an episode outcome')
        print(f'Evaluation totals over {trials} trials: {totals}', flush=True)

    def learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=None):
        from hil_yam_wandb import EpisodeCharts, actor_mse_samples, record_gradient_norms
        from serl_launcher.common.common import JaxRLTrainState

        if args.hil_bc_steps and not train_rlpd.checkpoints.latest_checkpoint(
                str(Path(train_rlpd.FLAGS.checkpoint_path).resolve())):
            from hil_bc_warmstart import pretrain_actor
            demonstrations = []
            for demo_path in train_rlpd.FLAGS.demo_path:
                with open(demo_path, 'rb') as stream:
                    demonstrations.extend(
                        ram_transition(row, args.hil_max_translation_mm_s, args.hil_max_rotation_rad_s,
                                       policy_hz=args.hil_policy_hz)
                        for row in pickle.load(stream))
            agent = pretrain_actor(agent, demonstrations, args.hil_bc_steps,
                                   train_rlpd.FLAGS.seed, wandb_logger)

        path = metrics_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        metrics = {}
        lock = Lock()
        episodes = EpisodeCharts()
        mse_samples = {}
        for replay_dir in args.hil_replay_from:
            for folder, store in (('buffer', replay_buffer), ('demo_buffer', demo_buffer)):
                files = (replay_dir / folder).glob('transitions_*.pkl')
                count = 0
                rows_for_mse = []
                for file in sorted(files, key=lambda p: int(p.stem.rsplit('_', 1)[1])):
                    with file.open('rb') as stream:
                        rows = pickle.load(stream)
                    for row in rows:
                        store.insert(row)
                    count += len(rows)
                    if folder == 'buffer' and wandb_logger is not None:
                        rows_for_mse.extend(rows)
                print(f'[HIL] Restored {count} transitions from {replay_dir / folder}', flush=True)
                if rows_for_mse:
                    try:
                        for name, rows in actor_mse_samples(replay_dir, rows_for_mse).items():
                            mse_samples.setdefault(name, []).extend(rows)
                    except ValueError as exc:
                        print(f'[HIL] Skipping W&B action MSE for this replay: {exc}', flush=True)

        if wandb_logger is not None:
            run = wandb_logger.run
            run.config.update({'gamma': train_rlpd.config.discount})
            run.define_metric('learner_step', hidden=True)
            run.define_metric('episode_charts/index', hidden=True)
            run.define_metric('episode_charts/*', step_metric='episode_charts/index')
            for group in ('actor', 'critic', 'grasp_critic', 'temperature', 'buffer'):
                run.define_metric(f'{group}/*', step_metric='learner_step')

        class MetricsLogger:
            def log(self, payload, step):
                with lock:
                    if wandb_logger is not None and payload:
                        chart_payload = dict(payload, learner_step=step)
                        if 'environment' in payload:
                            chart_payload['episode_charts'] = episodes.record(payload['environment'])
                        if 'critic' in payload:
                            chart_payload['buffer'] = dict(online=len(replay_buffer), demo=len(demo_buffer))
                        # Commit each event so two episodes at the same learner step
                        # are both preserved in the W&B history.
                        wandb_logger.log(chart_payload, step=None)
                    self.write_snapshot(payload, step)

            def write_snapshot(self, payload, step):
                for key, value in payload.items():
                    if key in ('critic', 'actor', 'grasp_critic') and isinstance(value, dict):
                        for name, number in value.items():
                            if name in ('predicted_qs', 'predicted_grasp_qs', 'critic_loss',
                                        'actor_loss', 'grasp_critic_loss'):
                                scalar = float(number)
                                if np.isfinite(scalar):
                                    metrics[name] = round(scalar, 5)
                temp = path.with_suffix('.tmp')
                try:
                    temp.write_text(json.dumps(dict(metrics, step=step, online=len(replay_buffer),
                                                    demo=len(demo_buffer))), encoding='utf-8')
                    temp.replace(path)
                except PermissionError:
                    pass

        logger = MetricsLogger()
        logger.log({}, step=0)
        original = record_gradient_norms(JaxRLTrainState) if wandb_logger is not None else None
        agent_type = type(agent)
        original_update = agent_type.update
        if mse_samples:
            jax = train_rlpd.jax
            batches = {
                name: (jax.tree_util.tree_map(lambda *parts: np.stack(parts),
                                             *(row['observations'] for row in rows)),
                       np.stack([row['actions'][:6] for row in rows]))
                for name, rows in mse_samples.items()
            }
            actor_updates = 0
            mse_seed = jax.random.PRNGKey(0)

            def update_with_mse(model, batch, *values, **kwargs):
                nonlocal actor_updates
                updated, info = original_update(model, batch, *values, **kwargs)
                if 'actor_loss' in info.get('actor', {}):
                    if actor_updates % 100 == 0:
                        for name, (obs, actions) in batches.items():
                            predicted = updated.sample_actions(obs, argmax=True, seed=mse_seed)
                            info['actor'][name] = float(np.mean((np.asarray(predicted)[..., :6] - actions) ** 2))
                    actor_updates += 1
                return updated, info

            agent_type.update = update_with_mse
        try:
            return upstream_learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=logger)
        finally:
            if mse_samples:
                agent_type.update = original_update
            if original is not None:
                JaxRLTrainState.apply_loss_fns = original

    train_rlpd.actor = actor
    train_rlpd.learner = learner

    try:
        train_rlpd.app.run(train_rlpd.main)
    except Exception:
        # Kit's fast shutdown can terminate the process before Python shows the error.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        for close in resources:
            close()


if __name__ == '__main__':
    main()
