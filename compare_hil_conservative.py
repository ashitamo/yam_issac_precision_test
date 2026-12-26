"""Compare conservative off-policy critic methods (TD, CQL, Cal-QL, APL) on frozen Stage 1 7D 10 Hz replay."""

import argparse
import json
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path
from threading import Lock

import numpy as np

from hil_yam_env import gripper_switch_penalty, ram_transition

METHODS = ('TD', 'CQL', 'CALQL', 'APL')


def compute_mc_returns(rows, ends, discount=0.97):
    """Attach discounted Monte Carlo return-to-go G_MC(s) to each transition in-place."""
    value = 0.0
    for row, end in zip(reversed(rows), reversed(ends), strict=True):
        reward = float(row['rewards'])
        value = reward + discount * (0.0 if end else value)
        row['mc'] = np.float32(value)


def row_fingerprint(row):
    return (
        row['observations']['state'].tobytes(),
        row['actions'].tobytes(),
        row['next_observations']['state'].tobytes(),
        float(row['rewards']),
    )


def load_stage1_dataset(
    root=Path('hil_serl_data'),
    *,
    discount=0.97,
    translation_mm_s=12.5,
    rotation_rad_s=0.2,
    policy_hz=10,
):
    """Load frozen Stage 1 7D 10 Hz demos + online/intervention replay with MC returns and source flags."""
    keys = ('observations', 'next_observations', 'actions', 'rewards', 'masks', 'dones', 'grasp_penalty')

    def normalize(raw):
        row = ram_transition(raw, translation_mm_s, rotation_rad_s, policy_hz=policy_hz)
        if 'grasp_penalty' not in row:
            opening_m = float(row['observations']['state'][0, -1])
            row = dict(row, grasp_penalty=np.float32(gripper_switch_penalty(opening_m, float(row['actions'][-1]))))
        else:
            row = dict(row, grasp_penalty=np.float32(row['grasp_penalty']))
        return {k: row[k] for k in keys}

    def read_shards(files):
        out = []
        for path in files:
            with path.open('rb') as stream:
                for raw in pickle.load(stream):
                    out.append(normalize(raw))
        return out

    demos = read_shards([root / 'demos/stage1_hole15_peg5_10hz_001.pkl'])
    compute_mc_returns(demos, [bool(r['dones']) for r in demos], discount=discount)
    for r in demos:
        r['is_demo'] = np.float32(1.0)

    online_all = []
    interventions_all = []
    for run_name in ('stage1_hole15_10hz_001', 'stage1_hole15_10hz_resume30k_001'):
        run_dir = root / 'runs' / run_name
        buf_dir = run_dir / 'actor_buffer' / 'buffer'
        intv_dir = run_dir / 'actor_buffer' / 'demo_buffer'
        buf_files = sorted(buf_dir.glob('transitions_*.pkl'), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
        intv_files = sorted(intv_dir.glob('transitions_*.pkl'), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
        online = read_shards(buf_files)
        intv = read_shards(intv_files)
        log_path = run_dir / 'actor' / 'actions.jsonl'
        ends = []
        with log_path.open(encoding='utf-8') as stream:
            for row in online:
                event = json.loads(next(stream))
                ends.append(bool(event.get('terminated') or event.get('truncated')))
        # Trim any trailing incomplete episode so MC returns are exact.
        last_end = max(i for i, end in enumerate(ends) if end) + 1
        online = online[:last_end]
        compute_mc_returns(online, ends[:last_end], discount=discount)
        lookup = {row_fingerprint(r): r['mc'] for r in online}
        for r in online:
            r['is_demo'] = np.float32(0.0)
        for r in intv:
            fp = row_fingerprint(r)
            if fp in lookup:
                r['mc'] = lookup[fp]
                r['is_demo'] = np.float32(1.0)
                interventions_all.append(r)
        online_all.extend(online)

    demos.extend(interventions_all)
    return online_all, demos


def make_conservative_critic_loss_fn(method, *, cql_alpha=0.2, num_ood_actions=4, apl_online_weight=0.25):
    """Build a JAX critic_loss_fn for SACAgentHybridSingleArm supporting TD, CQL, CALQL, and APL."""
    method = method.upper()
    if method not in METHODS:
        raise ValueError(f'Unknown method {method!r}; expected one of {METHODS}')

    import jax
    import jax.numpy as jnp

    def critic_loss_fn(self, batch, params, rng):
        batch_size = batch['rewards'].shape[0]
        actions = batch['actions'][..., :-1]  # 6D continuous arm actions

        rng, next_key, target_key, cur_key, rand_key, pi_key = jax.random.split(rng, 6)
        next_actions, next_log_probs = self._compute_next_actions(batch, next_key)
        target_next_qs = self.forward_target_critic(
            batch['next_observations'], next_actions, rng=target_key
        )
        if self.config['critic_subsample_size'] is not None:
            rng, sub_key = jax.random.split(rng)
            sub_idx = jax.random.randint(
                sub_key,
                (self.config['critic_subsample_size'],),
                0,
                self.config['critic_ensemble_size'],
            )
            target_next_qs = target_next_qs[sub_idx]
        target_next_min_q = target_next_qs.min(axis=0)
        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * target_next_min_q
        if self.config['backup_entropy']:
            temperature = self.forward_temperature()
            target_q = target_q - temperature * next_log_probs

        predicted_qs = self.forward_critic(
            batch['observations'], actions, rng=cur_key, grad_params=params
        )  # (E, B)
        target_qs = target_q[None].repeat(self.config['critic_ensemble_size'], axis=0)
        td_loss = jnp.mean((predicted_qs - target_qs) ** 2)
        critic_u = jnp.mean(jnp.abs(predicted_qs[0] - predicted_qs[1])) if predicted_qs.shape[0] >= 2 else 0.0

        info = {
            'td_loss': td_loss,
            'predicted_qs': jnp.mean(predicted_qs),
            'target_qs': jnp.mean(target_qs),
            'critic_u': critic_u,
            'rewards': batch['rewards'].mean(),
        }

        if method == 'TD' or cql_alpha == 0.0:
            info['critic_loss'] = td_loss
            info['cql_penalty'] = jnp.float32(0.0)
            return td_loss, info

        # Sample N uniform random actions and N current policy actions per state: shape (B, N, 6).
        rand_actions = jax.random.uniform(
            rand_key, shape=(batch_size, num_ood_actions, actions.shape[-1]), minval=-1.0, maxval=1.0
        )
        policy_dist = self.forward_policy(batch['observations'], rng=pi_key, train=False)
        pi_keys = jax.random.split(pi_key, num_ood_actions)
        pi_actions = jnp.stack([jax.lax.stop_gradient(policy_dist.sample(seed=k)) for k in pi_keys], axis=1)

        all_ood_actions = jnp.concatenate([rand_actions, pi_actions], axis=1)  # (B, 2N, 6)
        q_ood_all = self.forward_critic(
            batch['observations'], all_ood_actions, rng=rng, grad_params=params
        )  # (E, B, 2N)
        q_rand = q_ood_all[..., :num_ood_actions]
        q_pi = q_ood_all[..., num_ood_actions:]

        if method == 'CALQL':
            # Calibrate OOD policy Q-values with Monte Carlo return-to-go lower bound.
            mc_bound = batch['mc'][None, :, None]  # (1, B, 1)
            q_pi_eff = jnp.maximum(q_pi, mc_bound)
        else:
            q_pi_eff = q_pi

        cat_q = jnp.concatenate([q_rand, q_pi_eff], axis=-1)  # (E, B, 2N)
        cql_ood = jax.scipy.special.logsumexp(cat_q, axis=-1) - jnp.log(2.0 * num_ood_actions)  # (E, B)
        diff = cql_ood - predicted_qs  # (E, B)

        if method == 'APL':
            weights = jnp.where(batch['is_demo'] > 0.5, 1.0, apl_online_weight)[None, :]  # (1, B)
            cql_penalty = jnp.mean(weights * diff)
        else:
            cql_penalty = jnp.mean(diff)

        total_loss = td_loss + cql_alpha * cql_penalty
        info.update({
            'critic_loss': total_loss,
            'cql_penalty': cql_penalty,
            'q_ood': jnp.mean(cql_ood),
            'q_gap': jnp.mean(predicted_qs - cql_ood),
        })
        return total_loss, info

    return critic_loss_fn


def copy_checkpoint(source, destination):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--hil-repo', type=Path, default=Path('outputs/hil-serl-upstream'))
    parser.add_argument('--methods', nargs='+', default=['CQL'], choices=METHODS)
    parser.add_argument('--steps', type=int, default=40000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--discount', type=float, default=0.97)
    parser.add_argument('--cql-alpha', type=float, default=0.2)
    parser.add_argument('--cql-num-actions', type=int, default=4)
    parser.add_argument('--hil-port', type=int, default=6688)
    parser.add_argument('--checkpoint-period', type=int, default=5000)
    parser.add_argument('--checkpoint-staging', type=Path, default=None)
    parser.add_argument('--no-server', action='store_true', help='Run offline learner only (for smoke tests)')
    parser.add_argument('--debug', action='store_true', help='Disable W&B logging')
    args = parser.parse_args()

    examples = args.hil_repo.resolve() / 'examples'
    sys.path.insert(0, str(examples.parent / 'serl_launcher'))
    sys.path.insert(0, str(examples))

    import jax
    from flax.core import freeze
    from flax.training import checkpoints
    from agentlace.data.data_store import QueuedDataStore
    from agentlace.trainer import TrainerServer
    from serl_launcher.utils.launcher import make_sac_pixel_agent_hybrid_single_arm, make_trainer_config, make_wandb_logger
    from hil_yam_wandb import EpisodeCharts, record_gradient_norms

    print(f'[CONSERVATIVE] JAX backend: {jax.default_backend()}; devices: {jax.devices()}', flush=True)
    online, demos = load_stage1_dataset(discount=args.discount)
    print(f'[CONSERVATIVE] Loaded Stage 1 7D dataset: online={len(online)}, demos+intv={len(demos)}', flush=True)

    half_batch = args.batch_size // 2
    base_agent = make_sac_pixel_agent_hybrid_single_arm(
        seed=args.seed,
        sample_obs=demos[0]['observations'],
        sample_action=demos[0]['actions'],
        image_keys=['wrist'],
        encoder_type='resnet-pretrained',
        discount=args.discount,
    )
    record_gradient_norms(type(base_agent.state))
    critic_only = frozenset({'critic', 'grasp_critic'})
    all_nets = frozenset({'critic', 'grasp_critic', 'actor', 'temperature'})

    for method in args.methods:
        folder = (args.output / method / f'seed_{args.seed}').resolve()
        folder.mkdir(parents=True, exist_ok=True)
        type(base_agent).critic_loss_fn = make_conservative_critic_loss_fn(
            method, cql_alpha=args.cql_alpha, num_ood_actions=args.cql_num_actions
        )
        model = base_agent
        logger = None
        if not args.debug:
            logger = make_wandb_logger(project='hil-serl', description=f'stage1-conservative-{method}')
            logger.run.config.update(dict(
                method=method, gamma=args.discount, seed=args.seed, batch_size=args.batch_size,
                cql_alpha=args.cql_alpha, cql_num_actions=args.cql_num_actions,
            ))
            for grp in ('critic', 'grasp_critic', 'actor', 'temperature', 'buffer'):
                logger.run.define_metric(f'{grp}/*', step_metric='learner_step')
            logger.run.define_metric('episode_charts/*', step_metric='episode_charts/index')
            (folder.parent / 'wandb_url.txt').write_text(logger.run.url, encoding='utf-8')

        ready = [int(m.name.split('_')[-1]) for m in folder.glob('ready_*')]
        first = max(ready) if ready else 0
        if first > 0:
            model = model.replace(state=checkpoints.restore_checkpoint(str(folder), model.state, step=first))
            print(f'[{method}] Restored checkpoint at step {first}', flush=True)

        charts = EpisodeCharts()
        lock = Lock()
        current_step = first
        eval_log_path = folder / 'eval_episodes.jsonl'
        metrics_log_path = folder / 'learner_metrics.jsonl'

        def receive_stats(request, payload):
            if request == 'send-stats':
                with lock:
                    metrics = dict(payload, learner_step=current_step)
                    if 'environment' in payload:
                        ep_chart = charts.record(payload['environment'])
                        metrics['episode_charts'] = ep_chart
                        env_info = payload['environment']
                        ep_record = dict(
                            learner_step=current_step,
                            index=ep_chart['index'],
                            success=bool(env_info.get('success', False)),
                            reason=env_info.get('reason', ''),
                            steps=int(env_info.get('episode', {}).get('l', 0)),
                            return_val=float(env_info.get('episode', {}).get('r', 0.0)),
                            success_rate_20=ep_chart.get('success_rate_20'),
                            autonomous_success_rate_20=ep_chart.get('autonomous_success_rate_20'),
                        )
                        with eval_log_path.open('a', encoding='utf-8') as ef:
                            ef.write(json.dumps(ep_record) + '\n')
                        print(f'[{method}][EVAL] step={current_step} ep={ep_record["index"]} '
                              f'success={ep_record["success"]} reason={ep_record["reason"]} '
                              f'steps={ep_record["steps"]} rate20={ep_record["success_rate_20"]}', flush=True)
                    if logger is not None:
                        logger.log(metrics, step=None)
            return {}

        server = None
        if not args.no_server:
            server = TrainerServer(make_trainer_config(args.hil_port, args.hil_port + 1),
                                   request_callback=receive_stats)
            server.register_data_store('actor_env', QueuedDataStore(1))
            server.register_data_store('actor_env_intvn', QueuedDataStore(1))
            server.start(threaded=True)
            print(f'[{method}] Evaluator server ready on port {args.hil_port}', flush=True)
            server.publish_network(jax.device_get(model.state.params))

        t0 = time.monotonic()
        try:
            for step in range(first, args.steps + 1):
                if step > first:
                    rng = np.random.default_rng([args.seed, step])
                    for networks in (critic_only, all_nets):
                        rows = [pool[i] for pool in (online, demos) for i in rng.integers(len(pool), size=half_batch)]
                        batch = freeze(jax.tree_util.tree_map(lambda *v: np.stack(v), *rows))
                        model, info = model.update(batch, networks_to_update=networks)
                    current_step = step
                    if server is not None and step % 50 == 0:
                        server.publish_network(jax.device_get(model.state.params))
                    if step % 250 == 0 or step == args.steps:
                        elapsed = max(1e-6, time.monotonic() - t0)
                        rate = (step - first) / elapsed
                        c = info['critic']
                        gc = info['grasp_critic']
                        summary = dict(
                            method=method, step=step, it_s=round(rate, 2),
                            critic_loss=float(c['critic_loss']), td_loss=float(c['td_loss']),
                            cql_penalty=float(c['cql_penalty']),
                            predicted_qs=float(c['predicted_qs']),
                            q_ood=float(c.get('q_ood', 0.0)), q_gap=float(c.get('q_gap', 0.0)),
                            critic_u=float(c['critic_u']),
                            grasp_critic_loss=float(gc['grasp_critic_loss']),
                            actor_loss=float(info['actor']['actor_loss']),
                        )
                        print(json.dumps(summary), flush=True)
                        with metrics_log_path.open('a', encoding='utf-8') as mf:
                            mf.write(json.dumps(summary) + '\n')
                        if logger is not None:
                            with lock:
                                logger.log(dict(info, learner_step=step,
                                                buffer=dict(online=len(online), demo=len(demos))), step=None)
                if step == 0 or (args.checkpoint_period > 0 and step % args.checkpoint_period == 0) or step == args.steps:
                    if step != first or first == 0:
                        if args.checkpoint_staging:
                            with tempfile.TemporaryDirectory(dir=args.checkpoint_staging) as temp:
                                saved = checkpoints.save_checkpoint(temp, model.state, step)
                                copy_checkpoint(saved, folder / f'checkpoint_{step}')
                        else:
                            checkpoints.save_checkpoint(str(folder), model.state, step, keep=50)
                        (folder / f'ready_{step}').touch()
        finally:
            if server is not None:
                server.stop()
            if logger is not None:
                logger.run.finish()
        print(f'[{method}] Finished {args.steps} steps in {time.monotonic() - t0:.1f} s', flush=True)


if __name__ == '__main__':
    main()
