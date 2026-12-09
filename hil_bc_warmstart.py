"""Supervised warm start for the fixed-gripper SAC actor."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import freeze


def pretrain_actor(agent, rows, steps, seed, logger=None):
    if not rows:
        raise ValueError('BC warm start requires demonstrations')
    actions = np.stack([row['actions'] for row in rows])
    if actions.shape != (len(rows), 6) or not np.isfinite(actions).all():
        raise ValueError('BC warm start requires finite six-dimensional actions')
    keys = ('observations', 'next_observations', 'actions', 'rewards', 'masks', 'dones')
    dataset = jax.tree_util.tree_map(lambda *parts: np.stack(parts),
                                    *[{key: row[key] for key in keys} for row in rows])
    params = agent.state.params
    actor = params['modules_actor']
    optimizer = optax.adam(3e-4)
    opt_state = optimizer.init(actor)

    @jax.jit
    def update(actor, opt_state, obs, targets, key):
        def loss(weights):
            distribution = agent.forward_policy(obs, rng=key, train=True,
                grad_params=dict(params, modules_actor=weights))
            # Tanh Gaussian has open support, including when a demonstrator commands full speed.
            return -distribution.log_prob(jnp.clip(targets, -.999, .999)).mean()

        value, gradients = jax.value_and_grad(loss)(actor)
        updates, opt_state = optimizer.update(gradients, opt_state, actor)
        return optax.apply_updates(actor, updates), opt_state, value

    sampler = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    if logger is not None:
        logger.run.define_metric('bc/*', step_metric='bc_step')
        logger.run.config.update({'bc_steps': steps, 'bc_batch_size': 32, 'bc_learning_rate': 3e-4})
    for step in range(1, steps + 1):
        indices = sampler.integers(len(rows), size=32)
        batch = freeze(jax.tree_util.tree_map(lambda array: array[indices], dataset))
        actor, opt_state, loss = update(actor, opt_state, batch['observations'],
                                        batch['actions'], jax.random.fold_in(key, step))
        agent = agent.replace(state=agent.state.replace(params=dict(agent.state.params, modules_actor=actor)))
        agent, info = agent.update(batch, networks_to_update=frozenset({'critic', 'temperature'}))
        # Preserve the supervised actor even if an optimizer applies momentum to zero gradients.
        agent = agent.replace(state=agent.state.replace(params=dict(agent.state.params, modules_actor=actor)))
        if step == 1 or step % 100 == 0 or step == steps:
            value = float(loss)
            if not np.isfinite(value):
                raise RuntimeError(f'Non-finite BC loss at step {step}')
            print(f'[HIL] BC {step}/{steps}: NLL {value:.5f}', flush=True)
            if logger is not None:
                logger.log({'bc_step': step, 'bc': {'nll': value,
                    'critic_loss': float(info['critic']['critic_loss']),
                    'temperature_loss': float(info['temperature']['temperature_loss']),
                    'temperature': float(agent.forward_temperature())}}, step=None)
    return agent
