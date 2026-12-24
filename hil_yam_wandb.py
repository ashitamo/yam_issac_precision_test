"""Training metrics and the curated YAM W&B workspace."""

from collections import deque


def actor_mse_samples(replay_dir, transitions):
    """Recover episode outcomes from the actor log, including timeout boundaries."""
    import json
    import numpy as np

    log = replay_dir.parent / 'actor' / 'actions.jsonl'
    if not log.is_file():
        return {}
    pools = {'sucess_mse': [], 'fail_mse': []}
    episode = []
    with log.open(encoding='utf-8') as stream:
        for row in transitions:
            event = json.loads(next(stream, '{}'))
            if (event.get('reward') != row['rewards']
                    or event.get('terminated') != bool(row['dones'])
                    or not np.array_equal(np.asarray(event.get('executed_action'), dtype=np.float32),
                                          row['actions'])):
                raise ValueError(f'Actor log and replay transitions do not align: {log}')
            episode.append(row)
            if event['terminated'] or event['truncated']:
                if event['reason'] in ('success', 'timeout'):
                    pools['sucess_mse' if event['success'] else 'fail_mse'].extend(episode)
                episode.clear()
    rng = np.random.default_rng(42)
    return {name: [rows[i] for i in rng.choice(len(rows), min(128, len(rows)), replace=False)]
            for name, rows in pools.items() if rows}


def record_gradient_norms(state_type):
    import jax
    import optax

    original = state_type.apply_loss_fns

    def apply_loss_fns(state, loss_fns, pmap_axis=None, has_aux=False):
        if not has_aux:
            return original(state, loss_fns, pmap_axis=pmap_axis, has_aux=False)

        # Match upstream RNG ordering and aggregation. Measure the same
        # gradients passed to the optimizer, before optimizer transformations.
        tree = jax.tree_util.tree_structure(loss_fns)
        new_rng, *keys = jax.random.split(state.rng, tree.num_leaves + 1)
        keys = jax.tree_util.tree_unflatten(tree, keys)
        gradients_and_aux = jax.tree_util.tree_map(
            lambda loss, key: jax.grad(loss, has_aux=True)(state.params, key),
            loss_fns, keys,
        )
        if pmap_axis is not None:
            gradients_and_aux = jax.lax.pmean(gradients_and_aux, axis_name=pmap_axis)
        gradients = jax.tree_util.tree_map(lambda _, pair: pair[0], loss_fns, gradients_and_aux)
        metrics = jax.tree_util.tree_map(
            lambda _, pair: dict(pair[1], gradient_norm=optax.global_norm(pair[0]))
            if pair[1] else pair[1],
            loss_fns, gradients_and_aux,
        )
        return state.replace(rng=new_rng).apply_gradients(grads=gradients), metrics

    state_type.apply_loss_fns = apply_loss_fns
    return original


class EpisodeCharts:
    def __init__(self):
        self.count = 0
        self.recent = deque(maxlen=20)

    def record(self, environment):
        episode = environment['episode']
        steps = int(episode['intervention_steps'])
        length = int(episode.get('l', 0))
        success = int(environment['success'])
        intervention_rate = steps / length if length > 0 else 0.
        self.count += 1
        if environment['reason'] != 'operator_reset':
            self.recent.append((success, steps, length, intervention_rate))
        result = {
            'index': self.count,
            'return': float(episode['r']),
            'intervention_steps': steps,
            'intervention_rate': float(intervention_rate),
        }
        if length > 0:
            result['cycle_time_steps'] = length
        if self.recent:
            autonomous = [passed for passed, intv, _, _ in self.recent if intv == 0]
            result['success_rate_20'] = sum(passed for passed, _, _, _ in self.recent) / len(self.recent)
            result['autonomous_count_20'] = len(autonomous)
            result['intervention_rate_20'] = sum(rate for _, _, _, rate in self.recent) / len(self.recent)
            lengths = [ep_len for _, _, ep_len, _ in self.recent if ep_len > 0]
            if lengths:
                result['cycle_time_steps_20'] = sum(lengths) / len(lengths)
            succ_lengths = [ep_len for passed, _, ep_len, _ in self.recent if passed and ep_len > 0]
            if succ_lengths:
                result['cycle_time_success_20'] = sum(succ_lengths) / len(succ_lengths)
            if autonomous:
                result['autonomous_success_rate_20'] = sum(autonomous) / len(autonomous)
        return result


def publish_workspace(entity, project):
    from wandb_workspaces import workspaces
    from wandb_workspaces.reports.v2 import LinePlot

    episode = 'episode_charts/index'
    workspace = workspaces.Workspace(
        entity=entity, project=project, name='YAM Training Charts',
        auto_generate_panels=False,
        sections=[
            workspaces.Section(name='Episode Performance', panels=[
                LinePlot(title='Episode return', x=episode, y=['episode_charts/return']),
                LinePlot(title='Success rates (last 20 completed episodes)', x=episode,
                         y=['episode_charts/success_rate_20', 'episode_charts/autonomous_success_rate_20']),
                LinePlot(title='Autonomous sample count', x=episode, y=['episode_charts/autonomous_count_20']),
                LinePlot(title='Human intervention rate (last 20)', x=episode,
                         y=['episode_charts/intervention_rate', 'episode_charts/intervention_rate_20']),
                LinePlot(title='Cycle time in steps (last 20)', x=episode,
                         y=['episode_charts/cycle_time_steps', 'episode_charts/cycle_time_steps_20',
                            'episode_charts/cycle_time_success_20']),
                LinePlot(title='Human intervention steps', x=episode, y=['episode_charts/intervention_steps']),
            ]),
            workspaces.Section(name='Learner', panels=[
                LinePlot(title='Arm critic loss', x='learner_step', y=['critic/critic_loss']),
                LinePlot(title='Gripper critic loss', x='learner_step', y=['grasp_critic/grasp_critic_loss']),
                LinePlot(title='Actor loss', x='learner_step', y=['actor/actor_loss']),
                LinePlot(title='Actor action MSE by episode outcome', x='learner_step',
                         y=['actor/sucess_mse', 'actor/fail_mse']),
                LinePlot(title='Gradient norms before optimizer update', x='learner_step',
                         y=[f'{name}/gradient_norm' for name in ('actor', 'critic', 'grasp_critic', 'temperature')]),
                LinePlot(title='Replay buffer sizes', x='learner_step', y=['buffer/online', 'buffer/demo']),
            ]),
        ],
    )
    workspace.save()
    return workspace.url


if __name__ == '__main__':
    import argparse

    import wandb

    parser = argparse.ArgumentParser(description='Create the YAM Training Charts view in W&B')
    parser.add_argument('--entity', help='W&B account or team (defaults to your logged-in account)')
    parser.add_argument('--project', default='hil-serl')
    args = parser.parse_args()
    print(publish_workspace(args.entity or wandb.Api().default_entity, args.project))

