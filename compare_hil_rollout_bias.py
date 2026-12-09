"""Test whether the old rollout pool changes the return of the seed-42 X bias."""
import json
from pathlib import Path

import jax
import numpy as np
from flax.core import freeze
from flax.training import checkpoints

from offline_hil_5mm import make_sac_pixel_agent, read_rows


def main():
    root = Path('hil_serl_data')
    original = (root / 'analysis/offline_5mm_all_v1/seed_42').resolve()
    replay = root / 'runs/fixed20_5mm_001/actor_buffer/demo_buffer'
    demos = read_rows([root / 'demos/fixed20_5mm_001.pkl',
                       *[replay / f'transitions_{step}.pkl' for step in range(1000, 23001, 1000)]])
    rollout = read_rows([root / 'runs/fixed20_5mm_frozen_live_001/actor_buffer/buffer/transitions_1000.pkl'])
    starts = np.r_[0, np.flatnonzero([r['dones'] for r in rollout[:-1]]) + 1]
    # First 15 observations from rollouts in a separate run, never used for either training arm.
    indices = [i for start in starts for i in range(start, min(start + 15, len(rollout)))]
    obs = jax.tree_util.tree_map(lambda *v: np.stack(v), *[rollout[i]['observations'] for i in indices])
    agent = make_sac_pixel_agent(seed=42, sample_obs=demos[0]['observations'],
        sample_action=demos[0]['actions'], image_keys=['wrist'], encoder_type='resnet-pretrained', discount=.97)
    baseline = agent
    key = jax.random.PRNGKey(0)
    for step in range(3501):
        if step == 0:
            agent = agent.replace(state=checkpoints.restore_checkpoint(str(original), agent.state, step=0))
        else:
            rng = np.random.default_rng([42, step])
            for networks in ({'critic'}, {'critic', 'actor', 'temperature'}):
                rows = [demos[i] for i in rng.integers(len(demos), size=16)]
                batch = freeze(jax.tree_util.tree_map(lambda *v: np.stack(v), *rows))
                agent, _ = agent.update(batch, networks_to_update=frozenset(networks))
        if step in (0, 500, 1000, 3500):
            old = baseline.replace(state=checkpoints.restore_checkpoint(str(original), baseline.state, step=step))
            for label, model in (('old_rollout', old), ('human_only', agent)):
                act = model.sample_actions(obs, seed=key, argmax=True)
                opposite = act.at[:, 0].set(-act[:, 0])
                q = model.forward_critic(obs, act, rng=None, train=False)
                q_other = model.forward_critic(obs, opposite, rng=None, train=False)
                x = np.asarray(act[:, 0])
                print(json.dumps(dict(step=step, group=label, count=len(x), mean_x=float(x.mean()),
                                      positive=float((x > 0).mean()), mean_q_gap=float((q-q_other).mean()))), flush=True)


if __name__ == '__main__':
    main()
