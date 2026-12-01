"""Collect successful insertion-only demonstrations for HIL-SERL."""

import argparse
from pathlib import Path
import pickle

import numpy as np

from hil_yam_env import YamInsertion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--human', action='store_true', help='Use Xbox or keyboard in the simulator window')
    args = parser.parse_args()
    if args.episodes < 1 or args.output.exists():
        parser.error('Use a positive episode count and a new output file')
    env = YamInsertion(device=args.device, headless=not args.human, intervention=args.human,
                       diagnostics=args.output.with_name(args.output.stem + '_diagnostics'))
    transitions = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset()
            while True:
                if args.human:
                    next_obs, reward, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
                else:
                    next_obs, reward, terminated, truncated, info = env.step_expert()
                assert env.observation_space.contains(next_obs)
                transitions.append(dict(observations=obs, next_observations=next_obs,
                    actions=info['executed_action'], rewards=reward, masks=1.0 - terminated,
                    dones=terminated, infos=info))
                obs = next_obs
                if terminated or truncated:
                    if not info['success']:
                        raise RuntimeError(f'Demo {episode + 1} failed: {info["reason"]}, '
                                           f'radial violation {info["max_radial_violation_m"]:.6f} m')
                    print(f'Demo {episode + 1}/{args.episodes} passed ({len(transitions)} total steps)', flush=True)
                    break
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('xb') as stream:
            pickle.dump(transitions, stream)
    finally:
        env.close()


if __name__ == '__main__':
    main()
