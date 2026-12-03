"""Training metrics and the curated YAM W&B workspace."""

from collections import deque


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
        steps = episode['intervention_steps']
        success = int(environment['success'])
        self.count += 1
        if environment['reason'] != 'operator_reset':
            self.recent.append((success, steps))
        result = {
            'index': self.count,
            'return': float(episode['r']),
            'intervention_steps': steps,
        }
        if self.recent:
            autonomous = [passed for passed, steps in self.recent if steps == 0]
            result['success_rate_20'] = sum(passed for passed, _ in self.recent) / len(self.recent)
            result['autonomous_count_20'] = len(autonomous)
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
                LinePlot(title='Human intervention steps', x=episode, y=['episode_charts/intervention_steps']),
            ]),
            workspaces.Section(name='Learner', panels=[
                LinePlot(title='Arm critic loss', x='learner_step', y=['critic/critic_loss']),
                LinePlot(title='Gripper critic loss', x='learner_step', y=['grasp_critic/grasp_critic_loss']),
                LinePlot(title='Actor loss', x='learner_step', y=['actor/actor_loss']),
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

