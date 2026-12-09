"""Evaluate immutable offline checkpoints continuously on fixed starts in Isaac Sim."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from hil_yam_env import YamInsertion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    sys.path.insert(0, str(Path('outputs/hil-serl-upstream/serl_launcher').resolve()))
    import jax
    from flax.training import checkpoints
    from serl_launcher.utils.launcher import make_sac_pixel_agent

    env = YamInsertion(headless=True, near_start=True, reset_jitter=True, limit_workspace=True,
                       wrist_resolution='720p', diagnostics=root/'eval_diagnostics')
    try:
        obs, _ = env.reset(seed=100)
        agent = make_sac_pixel_agent(seed=42, sample_obs=obs, sample_action=np.zeros(6,np.float32),
            image_keys=['wrist'], encoder_type='resnet-pretrained', discount=.97)
        key = jax.random.PRNGKey(0)
        schedule = [0, *range(500,10001,500), *range(12000,100001,2000)]
        report = root/'episodes.jsonl'
        history = [json.loads(line) for line in report.read_text().splitlines()] if report.exists() else []
        done = {(r['seed'],r['step'],r['start'],r['mode']) for r in history}
        def rollout(seed, step, start, mode):
            ident = (seed,step,start,mode)
            if ident in done:
                return
            obs, reset = env.reset(seed=start, options={'reset_physics':True})
            trace = []
            for tick in range(650):
                a = np.array(agent.sample_actions(obs, seed=key, argmax=True), copy=True)
                tip = env.insertion_geometry()['tip_offset_m']
                if tick == 0:
                    initial = tip.tolist()
                    flipped = a.copy()
                    flipped[0] *= -1
                    q = [np.asarray(agent.forward_critic(obs, v, rng=None, train=False)).ravel().tolist()
                         for v in (a,flipped)]
                    if mode == 'flip_x':
                        a = flipped
                obs, _, terminated, truncated, info = env.step(a)
                if tick < 15:
                    end = env.insertion_geometry()['tip_offset_m']
                    trace.append(dict(action=a.tolist(), before=tip.tolist(), after=end.tolist(),
                                      tcp_xyz=obs['state'][0,12:15].tolist()))
                if terminated or truncated:
                    break
            else:
                raise RuntimeError('No terminal event within 650 steps')
            row = dict(seed=seed,step=step,start=start,mode=mode,initial=initial,first_q=q,
                       trace=trace,reset=reset,success=bool(info['success']),reason=info['reason'],steps=tick+1)
            with report.open('a') as f:
                f.write(json.dumps(row)+'\n')
            done.add(ident)
            history.append(row)
            print(seed,step,start,mode,row['reason'],flush=True)
        for seed in (42,43,44):
            last_rate = 0
            confirmed = False
            first = True
            for step in schedule:
                folder = root/f'seed_{seed}'
                while not (folder/f'ready_{step}').exists():
                    time.sleep(2)
                agent = agent.replace(state=checkpoints.restore_checkpoint(str(folder),agent.state,step=step))
                for start in range(100,110):
                    rollout(seed,step,start,'policy')
                rows = [r for r in history if r['seed']==seed and r['step']==step and r['mode']=='policy']
                rate = np.mean([r['success'] for r in rows])
                if step in (0,5000,10000,50000,100000) or (first and rate>0) or (not confirmed and min(rate,last_rate)>=.8):
                    for start in range(100,110):
                        rollout(seed,step,start,'flip_x')
                if rate>0:
                    first=False
                if not confirmed and min(rate,last_rate)>=.8:
                    for start in range(1000,1020):
                        rollout(seed,step,start,'holdout')
                    confirmed=True
                last_rate=rate
    finally:
        env.close()


if __name__ == '__main__':
    main()
