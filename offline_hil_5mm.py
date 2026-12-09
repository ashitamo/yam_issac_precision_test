"""Train fixed-gripper SAC on the frozen December 3 replay, without a live actor server."""
import argparse
import json
import pickle
from pathlib import Path

import jax
import numpy as np
from flax.core import freeze
from flax.training import checkpoints
from serl_launcher.utils.launcher import make_sac_pixel_agent

from hil_yam_env import ram_transition


def read_rows(files):
    result = []
    keys = ('observations', 'next_observations', 'actions', 'rewards', 'masks', 'dones')
    for file in files:
        with file.open('rb') as stream:
            for raw in pickle.load(stream):
                row = ram_transition(raw)
                result.append({k: row[k] for k in keys})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    args = parser.parse_args()
    if jax.default_backend() != 'gpu':
        raise RuntimeError('GPU learner unavailable')
    root = Path('hil_serl_data')
    replay = root / 'runs/fixed20_5mm_001/actor_buffer'
    def files(folder):
        return [replay / folder / f'transitions_{i}.pkl' for i in range(1000, 23001, 1000)]
    online = read_rows(files('buffer'))
    demos = read_rows([root/'demos/fixed20_5mm_001.pkl', *files('demo_buffer')])
    assert (len(online), len(demos)) == (23001, 5503)
    print('Frozen replay:', len(online), len(demos), flush=True)
    schedule = {0, *range(500, 10001, 500), *range(12000, 100001, 2000)}
    for seed in args.seeds:
        out = args.output.resolve() / f'seed_{seed}'
        out.mkdir(parents=True, exist_ok=True)
        agent = make_sac_pixel_agent(seed=seed, sample_obs=demos[0]['observations'],
            sample_action=demos[0]['actions'], image_keys=['wrist'], encoder_type='resnet-pretrained', discount=.97)
        def batch(rng):
            rows = [pool[i] for pool in (online, demos) for i in rng.integers(len(pool), size=8)]
            return freeze(jax.tree_util.tree_map(lambda *v: np.stack(v), *rows))
        latest = checkpoints.latest_checkpoint(str(out))
        start = 0
        if latest:
            agent = agent.replace(state=checkpoints.restore_checkpoint(str(out), agent.state))
            start = int(Path(latest).name.split('_')[-1])
        for step in range(start, 100001):
            if step > start:
                rng = np.random.default_rng([seed, step])
                agent, _ = agent.update(batch(rng), networks_to_update=frozenset({'critic'}))
                agent, info = agent.update(batch(rng), networks_to_update=frozenset({'critic','actor','temperature'}))
                if step % 100 == 0:
                    print(json.dumps(dict(seed=seed, step=step, critic_loss=float(info['critic']['critic_loss']))), flush=True)
            if step in schedule:
                if not (step == start and latest):
                    checkpoints.save_checkpoint(str(out), agent.state, step, keep=len(schedule))
                (out / f'ready_{step}').touch()


if __name__ == '__main__':
    main()
