"""Compare five critic targets on the same frozen YAM replay."""
import argparse
import json
import shutil
import tempfile
from threading import Lock
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import freeze
from flax.training import checkpoints
from agentlace.data.data_store import QueuedDataStore
from agentlace.trainer import TrainerServer
from serl_launcher.utils.launcher import make_trainer_config, make_wandb_logger

from hil_yam_wandb import EpisodeCharts, actor_mse_samples, record_gradient_norms
from offline_hil_5mm import make_sac_pixel_agent, read_rows

TARGETS = {'A': (0, 0), 'B': (1, 1), 'C': (0, 1), 'D': (2, 2), 'E': (3, 3)}


def critic_loss(agent, batch, params, rng):
    rng, key = jax.random.split(rng)
    next_actions, _ = agent._compute_next_actions(batch, key)
    next_q = agent.forward_target_critic(batch['next_observations'], next_actions, rng=rng).min(0)
    td = batch['rewards'] + .97 * batch['masks'] * next_q
    mc = batch['mc']
    mode = batch['mode']
    target = jnp.where(mode == 1, mc, jnp.where(mode == 3, jnp.maximum(td, batch['mc_infinite']), td))
    q = agent.forward_critic(batch['observations'], batch['actions'], rng=rng, grad_params=params)
    error = jnp.where(mode == 2, .5 * ((q-td)**2 + (q-mc)**2), (q-target)**2)
    loss = error.mean()
    effective_target = jnp.where(mode == 2, .5 * (td + mc), target)
    return loss, dict(critic_loss=loss, predicted_qs=q.mean(),
                      target_qs=effective_target.mean(), rewards=batch['rewards'].mean())


def returns(rows, ends):
    value = 0.
    infinite = 0.
    for row, end in zip(reversed(rows), reversed(ends), strict=True):
        reward = float(row['rewards'])
        value = reward + .97 * (0. if end else value)
        infinite = reward / (1. - .97) if end else reward + .97 * infinite
        row['mc'] = np.float32(value)
        row['mc_infinite'] = np.float32(infinite)


def fingerprint(row):
    return (row['observations']['state'].tobytes(), row['actions'].tobytes(),
            row['next_observations']['state'].tobytes(), float(row['rewards']))


def copy_checkpoint(source, destination):
    """Copy checkpoint contents to the shared drive without Linux metadata."""
    source = Path(source)
    destination.mkdir(parents=True, exist_ok=True)
    for entry in source.rglob('*'):
        target = destination / entry.relative_to(source)
        if entry.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(entry, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--groups', default='ABCDE')
    parser.add_argument('--hil-port', type=int, default=6588)
    parser.add_argument('--checkpoint-staging', type=Path,
                        help='Linux filesystem directory for atomic Orbax saves before copying to shared storage')
    args = parser.parse_args()
    root = Path('hil_serl_data')
    original = root/'runs/fixed20_5mm_001'
    def shards(group):
        return [original/'actor_buffer'/group/f'transitions_{i}.pkl' for i in range(1000,23001,1000)]
    online = read_rows(shards('buffer'))
    demos = read_rows([root/'demos/fixed20_5mm_001.pkl'])
    corrections = read_rows(shards('demo_buffer'))
    with (original/'actor/actions.jsonl').open() as stream:
        ends = []
        for row in online:
            event = json.loads(next(stream))
            np.testing.assert_array_equal(row['actions'], np.asarray(event['executed_action'], np.float32))
            assert row['rewards'] == event['reward'] and bool(row['dones']) == event['terminated']
            ends.append(event['terminated'] or event['truncated'])
    # The dump ends mid-episode. Give all groups the identical complete data.
    last = max(i for i,end in enumerate(ends) if end) + 1
    online = online[:last]
    mse_rows = actor_mse_samples(original/'actor_buffer', online)
    mse_batches = {
        name: (jax.tree_util.tree_map(lambda *values: np.stack(values),
                                     *(row['observations'] for row in rows)),
               np.stack([row['actions'] for row in rows]))
        for name, rows in mse_rows.items()
    }
    returns(online, ends[:last])
    returns(demos, [row['dones'] for row in demos])
    lookup = {fingerprint(row): (row['mc'], row['mc_infinite']) for row in online}
    matched = [dict(row, mc=lookup[fingerprint(row)][0], mc_infinite=lookup[fingerprint(row)][1])
               for row in corrections if fingerprint(row) in lookup]
    print('DATA',len(online),len(demos),len(matched),flush=True)
    demos.extend(matched)
    start = make_sac_pixel_agent(seed=42,sample_obs=demos[0]['observations'],
        sample_action=demos[0]['actions'],image_keys=['wrist'],encoder_type='resnet-pretrained',discount=.97)
    type(start).critic_loss_fn = critic_loss
    record_gradient_norms(type(start.state))
    for group in args.groups:
        folder = (args.output/group/'seed_42').resolve()
        folder.mkdir(parents=True,exist_ok=True)
        model = start
        modes = TARGETS[group]
        logger = make_wandb_logger(project='hil-serl', description=f'critic-target-{group}')
        logger.run.config.update(dict(variant=group, gamma=.97, seed=42, batch_size=16))
        logger.run.define_metric('critic/*', step_metric='learner_step')
        logger.run.define_metric('actor/*', step_metric='learner_step')
        logger.run.define_metric('temperature/*', step_metric='learner_step')
        logger.run.define_metric('buffer/*', step_metric='learner_step')
        logger.run.define_metric('episode_charts/*', step_metric='episode_charts/index')
        (folder.parent/'wandb_url.txt').write_text(logger.run.url)
        ready = [int(marker.name.split('_')[-1]) for marker in folder.glob('ready_*')]
        latest = max(ready) if ready else None
        first = 0
        if latest is not None:
            first = latest
            model = model.replace(state=checkpoints.restore_checkpoint(str(folder),model.state,step=first))
        charts = EpisodeCharts()
        lock = Lock()
        current_step = first

        def receive_stats(request, payload):
            if request == 'send-stats':
                with lock:
                    metrics = dict(payload, learner_step=current_step)
                    if 'environment' in payload:
                        metrics['episode_charts'] = charts.record(payload['environment'])
                    logger.log(metrics, step=None)
            return {}

        server = TrainerServer(make_trainer_config(args.hil_port, args.hil_port + 1),
                               request_callback=receive_stats)
        server.register_data_store('actor_env', QueuedDataStore(1))
        server.register_data_store('actor_env_intvn', QueuedDataStore(1))
        server.start(threaded=True)
        print(f'{group}: evaluator server ready on {args.hil_port}', flush=True)
        server.publish_network(jax.device_get(model.state.params))
        for step in range(first,args.steps+1):
            if step > first:
                rng = np.random.default_rng([42,step])
                for networks in ({'critic'},{'critic','actor','temperature'}):
                    rows = [dict(pool[i],mode=np.int8(mode)) for pool,mode in zip((online,demos),modes)
                            for i in rng.integers(len(pool),size=8)]
                    batch = freeze(jax.tree_util.tree_map(lambda *v:np.stack(v),*rows))
                    model,info = model.update(batch,networks_to_update=frozenset(networks))
                current_step = step
                if step % 50 == 0:
                    server.publish_network(jax.device_get(model.state.params))
                if step % 250 == 0:
                    print(json.dumps(dict(group=group,step=step,critic_loss=float(info['critic']['critic_loss']))),flush=True)
                    for name, (obs, actions) in mse_batches.items():
                        prediction = model.sample_actions(obs, argmax=True)
                        info['actor'][name] = float(np.mean((np.asarray(prediction) - actions) ** 2))
                    with lock:
                        logger.log(dict(info, learner_step=step,
                                        buffer=dict(online=2*len(online), demo=2*len(demos))), step=None)
            if step == 0 or step % 5000 == 0 or step == args.steps:
                if step != first or latest is None:
                    if args.checkpoint_staging:
                        with tempfile.TemporaryDirectory(dir=args.checkpoint_staging) as temp:
                            saved = checkpoints.save_checkpoint(temp,model.state,step)
                            copy_checkpoint(saved, folder/f'checkpoint_{step}')
                    else:
                        checkpoints.save_checkpoint(str(folder),model.state,step,keep=args.steps//5000+2)
                (folder/f'ready_{step}').touch()
        server.stop()
        logger.run.finish()


if __name__ == '__main__':
    main()
