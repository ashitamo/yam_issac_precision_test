"""Fit a supervised arm policy and evaluate held insertion and release controls."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hil_yam_env import ACTION_UNITS, YamInsertion, ram_transition


def features(obs):
    # TCP xyz in meters and a pooled RGB wrist image from the policy observation.
    image = obs['wrist'].reshape(16, 8, 16, 8, 3).mean((1, 3)) / 255.
    return np.r_[obs['state'][0, 12:15], image.ravel()].astype('float32')


def arm_network(size):
    return nn.Sequential(nn.Linear(size, 64), nn.ReLU(), nn.Linear(64, 6))


def fit(path, output):
    with path.open('rb') as stream:
        rows = [ram_transition(row) for row in pickle.load(stream)]
    x, y, groups = [], [], []
    episode, released = 0, False
    for row in rows:
        released |= row['actions'][6] > 0
        if not released:
            x.append(features(row['observations']))
            y.append(row['actions'][:6])
            groups.append(episode)
        if row['dones']:
            episode += 1
            released = False
    train = np.array(groups) < episode - 2
    x, y = torch.tensor(np.stack(x)), torch.tensor(np.stack(y))
    mean = x[train].mean(0)
    scale = x[train].std(0)
    scale[:3].clamp_(min=.001)
    scale[3:].clamp_(min=.03)
    x = ((x - mean) / scale).clamp(-5, 5)
    net = arm_network(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    ids = torch.where(torch.tensor(train))[0]
    for _ in range(60):
        for batch in ids[torch.randperm(len(ids))].split(128):
            loss = (net(x[batch]) - y[batch]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(dict(action_units=ACTION_UNITS, weights=net.state_dict(), mean=mean, scale=scale,
                    inactive=y[train].abs().amax(0) == 0), output / 'bc.pt')
    print('Held-out arm MAE:', (net(x[~train]) - y[~train]).abs().mean(0).tolist(), flush=True)

    return policy(net, mean, scale, y[train].abs().amax(0) == 0)


def policy(net, mean, scale, inactive):
    def predict(obs):
        with torch.no_grad():
            arm = net(((torch.tensor(features(obs)) - mean) / scale).clamp(-5, 5))
        # Demonstrations have a constant zero target on all three rotation axes.
        arm[inactive] = 0
        return arm.clamp(-1, 1).numpy()

    return predict


def replay_fixed_demos(path, output):
    from collect_hil_yam import save_transitions

    with path.open('rb') as stream:
        source = [ram_transition(row) for row in pickle.load(stream)]
    ends = np.flatnonzero([row['dones'] for row in source]) + 1
    env = YamInsertion(headless=True, reset_jitter=True, limit_workspace=True, 
                       wrist_resolution='720p')
    verified = []
    try:
        with (output / 'results.jsonl').open('x') as report:
            for number, (start, end) in enumerate(zip(np.r_[0, ends[:-1]], ends), 1):
                demo = source[start:end]
                offset = demo[0]['infos']['reset_xy_offset_m']
                obs, _ = env.reset(options={'reset_physics': True, 'reset_xy_offset_m': offset})
                release = next(i for i, row in enumerate(demo) if row['actions'][6] > 0)
                episode = []
                depth = 0.
                for i in range(release + 15):
                    arm = demo[i]['actions'][:6] if i < release else np.zeros(6, np.float32)
                    nxt, reward, done, timeout, info = env.step(arm)
                    geo = env.insertion_geometry()
                    if geo['geometry_inside']:
                        depth = max(depth, float(geo['depth'] * 1000))
                    episode.append(dict(observations=obs, next_observations=nxt, actions=arm.copy(),
                                        rewards=reward, masks=1.-done, dones=done, infos=info))
                    obs = nxt
                    if done or timeout:
                        break
                if info['success']:
                    verified.extend(episode)
                    save_transitions(output / 'fixed_verified.pkl', verified)
                result = dict(demo=number, steps=len(episode), reason=info['reason'], depth_mm=depth,
                              success=bool(info['success']))
                print(json.dumps(result), file=report, flush=True)
                print(result, flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('demo', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--inspect-checkpoint', type=Path,
                        help='Replay BC with existing weights and save paired camera images at the rim')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(42, 52)))
    parser.add_argument('--impedance', action='store_true')
    parser.add_argument('--verify-fixed-demos', action='store_true',
                        help='Replay the recorded arm actions under the six-axis environment and save verified successes')
    parser.add_argument('--vertical-only', action='store_true',
                        help='Keep only the BC policy vertical command to measure the contribution of lateral correction')
    parser.add_argument('--release-after-insertion', action='store_true',
                        help='For BC inspection, command release once held insertion reaches 25 mm')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.verify_fixed_demos:
        replay_fixed_demos(args.demo, args.output)
        return
    torch.manual_seed(42)
    torch.set_num_threads(2)
    if args.inspect_checkpoint:
        model = torch.load(args.inspect_checkpoint, map_location='cpu', weights_only=True)
        if model.get('action_units') != ACTION_UNITS:
            parser.error('This BC checkpoint uses legacy action units. Refit BC with converted demonstrations.')
        net = arm_network(len(model['mean']))
        net.load_state_dict(model['weights'])
        # The initial six-axis baseline froze the three unobserved rotation targets.
        inactive = model.get('inactive', torch.tensor([False] * 3 + [True] * 3))
        predict = policy(net, model['mean'], model['scale'], inactive)
    else:
        predict = fit(args.demo, args.output)
    env = YamInsertion(headless=True, learned_gripper=True, reset_jitter=True, limit_workspace=True,
                       wrist_resolution='720p', impedance=args.impedance)
    try:
        with (args.output / 'results.jsonl').open('x') as stream:
            for mode in (('bc',) if args.inspect_checkpoint else ('guided', 'bc', 'open_only')):
                for seed in (args.seeds[:1] if mode == 'guided' else args.seeds):
                    obs, _ = env.reset(seed=seed, options={'reset_physics': True})
                    rim = None
                    depth = 0.
                    opened = False
                    for step in range(1, 602):
                        geo = env.insertion_geometry()
                        if mode == 'guided':
                            opened |= geo['geometry_inside'] and geo['depth'] >= .026
                            delta = np.array([0., 0., -.027]) - geo['tip_offset_m']
                            if np.linalg.norm(delta[:2]) > .00025:
                                delta[2] = 0.
                            action = np.r_[np.clip(delta / .01, -.075, .075), np.zeros(3), 1 if opened else -1]
                        elif mode == 'bc':
                            if args.release_after_insertion:
                                held = np.linalg.norm(env._peg_in_tcp() - env.grasp_offset) <= .002
                                opened |= bool(held and geo['geometry_inside'] and geo['depth'] >= .025)
                            action = np.r_[np.zeros(6) if opened else predict(obs), 1. if opened else -1.]
                            if args.vertical_only:
                                action[:2] = 0.
                                action[3:6] = 0.
                        else:
                            action = np.r_[np.zeros(6), 1.]
                        obs, _, done, timeout, info = env.step(action)
                        geo = env.insertion_geometry()
                        tip = geo['tip_offset_m']
                        if rim is None and tip[2] <= .003:
                            rim = float(np.linalg.norm(tip[:2]) * 1000)
                            if args.inspect_checkpoint:
                                from PIL import Image

                                Image.fromarray(env.wrist_display_rgb).save(args.output / f'{seed}_raw.png')
                                Image.fromarray(obs['wrist'][0]).save(args.output / f'{seed}_policy.png')
                        if geo['geometry_inside']:
                            depth = max(depth, float(geo['depth'] * 1000))
                        if done or timeout:
                            break
                    row = dict(mode=mode, seed=seed, impedance=args.impedance,
                               vertical_only=args.vertical_only, auto_release=args.release_after_insertion,
                               steps=step, rim_xy_mm=rim, depth_mm=depth,
                               release_eligible=bool(env.low.release_eligible[0]), success=bool(info['success']))
                    print(json.dumps(row), file=stream, flush=True)
                    print(row, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
