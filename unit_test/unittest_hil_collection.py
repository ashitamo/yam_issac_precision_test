import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from collect_hil_yam import collect


class CollectionTests(unittest.TestCase):
    def test_intervention_replay_commands_match_policy_in_shared_units(self):
        from hil_yam_env import YamInsertion

        env = YamInsertion(fake=True, limit_workspace=True, max_translation_mm_s=30., max_rotation_rad_s=.6)
        env.opening = .007
        for source in ('keyboard', 'xbox', 'scripted'):
            for raw in ([.08, -.08, .08, 0., 0., 0.], [1., -.4, .5, .9, -.8, .7]):
                recorded, actual = env._cartesian_command(np.array(raw, np.float32), source)
                replayed, predicted = env._cartesian_command(recorded, 'policy')
                np.testing.assert_allclose(replayed, recorded, atol=1e-7)
                np.testing.assert_allclose(predicted, actual, atol=1e-8)

    def test_pause_retry_and_save_two_successful_episodes_in_one_session(self):
        env = Mock()
        env.action_space.shape = (6,)
        env.launcher.app.is_running.return_value = True
        env.closed_opening = .007
        panel = SimpleNamespace(status=SimpleNamespace(text=''), paused=True, reset_requested=False)
        env.sim.render.side_effect = lambda: setattr(panel, 'paused', False)
        env.reset.side_effect = [(attempt, {}) for attempt in (0, 1, 2)]

        def finish(attempt, success):
            info = dict(executed_action=np.zeros(6, np.float32),
                        cartesian_action=np.r_[np.zeros(6), .06], success=success,
                        reason='success' if success else 'timeout', max_radial_violation_m=0.)
            return attempt, float(success), success, not success, info

        env.step.side_effect = [finish(0, False), finish(1, True), finish(2, True)]
        panel.wait_for_reset = Mock(side_effect=lambda _: setattr(panel, 'reset_requested', True))
        with TemporaryDirectory() as directory, patch('collect_hil_yam.time.sleep'):
            path = Path(directory) / 'demo.pkl'
            collect(env, SimpleNamespace(output=path, episodes=2), panel)
            with path.open('rb') as stream:
                self.assertEqual([row['observations'] for row in pickle.load(stream)], [1, 2])
        env.sim.render.assert_called_once()
        self.assertEqual(env.step.call_count, 3)
        self.assertEqual(env.reset.call_count, 3)
        self.assertEqual(panel.wait_for_reset.call_count, 2)

    def test_stage1_hole_and_peg_jitter_expand_workspace_limits(self):
        from hil_yam_env import YamInsertion, project_insertion_target

        base = YamInsertion(fake=True)
        self.assertEqual(base.reset_jitter_radius_m, 0.)
        self.assertEqual(base.hole_jitter_radius_m, 0.)
        self.assertAlmostEqual(base.workspace_xy_limit_m, 0.025)

        stage1 = YamInsertion(fake=True, reset_jitter_mm=10., hole_jitter_mm=20.)
        self.assertTrue(stage1.reset_jitter)
        self.assertAlmostEqual(stage1.reset_jitter_radius_m, 0.010)
        self.assertAlmostEqual(stage1.hole_jitter_radius_m, 0.020)
        self.assertAlmostEqual(stage1.workspace_xy_limit_m, 0.055)

        pregrasp = np.array([[0.265, 0.065, 0.10, 0., 0., 0., 1.]])
        far_target = np.array([[0.265 + 0.050, 0.065 - 0.080, 0.05, 0., 0., 0., 1.]])
        bounded = project_insertion_target(far_target, pregrasp, xy_limit_m=stage1.workspace_xy_limit_m)
        self.assertAlmostEqual(bounded[0, 0], 0.265 + 0.050, places=6)
        self.assertAlmostEqual(bounded[0, 1], 0.065 - 0.055, places=6)

        with self.assertRaises(ValueError):
            YamInsertion(fake=True, hole_jitter_mm=-1.)
        with self.assertRaises(ValueError):
            YamInsertion(fake=True, reset_jitter_mm=-2.)

        stage2 = YamInsertion(fake=True, pick_and_insert=True, pick_peg_distance_mm=60., learned_gripper=True)
        self.assertTrue(stage2.pick_and_insert)
        self.assertAlmostEqual(stage2.pick_peg_distance_m, 0.060)
        self.assertAlmostEqual(stage2.workspace_xy_limit_m, 0.095)
        self.assertAlmostEqual(stage2.workspace_z_max_m, 0.055)
        with self.assertRaises(ValueError):
            YamInsertion(fake=True, pick_and_insert=True, pick_peg_distance_mm=20., learned_gripper=True)

    def test_critic_delta_q_and_uncertainty_guidance(self):
        from train_hil_yam import estimate_action_q_with_uncertainty, summarize_critic_guidance

        class FakeDist:
            def stddev(self):
                return np.array([0.12, 0.14, 0.16, 0.10, 0.10, 0.10], dtype=np.float32)

        class FakeModel:
            def forward_critic(self, obs, action, rng=None, train=False):
                return np.array([0.80, 0.60], dtype=np.float32) if action[0] > 0 else np.array([0.20, 0.10], dtype=np.float32)

            def forward_grasp_critic(self, obs, rng=None, train=False):
                return np.array([0.1, 0.2, 0.9], dtype=np.float32)

            def forward_policy(self, obs, rng=None, train=False):
                return FakeDist()

        model = FakeModel()
        pol_q, pol_jaw, pol_u, pol_std = estimate_action_q_with_uncertainty(model, {}, np.array([-0.5, 0, 0, 0, 0, 0, 1], dtype=np.float32))
        self.assertAlmostEqual(float(pol_q), 0.15, places=5)
        self.assertAlmostEqual(float(pol_u), 0.10, places=5)
        self.assertAlmostEqual(float(pol_jaw), 0.9, places=5)
        self.assertAlmostEqual(float(pol_std), 0.12, places=5)

        hum_q, _, hum_u, _ = estimate_action_q_with_uncertainty(model, {}, np.array([0.5, 0, 0, 0, 0, 0], dtype=np.float32))
        self.assertAlmostEqual(float(hum_q), 0.70, places=5)
        self.assertAlmostEqual(float(hum_u), 0.20, places=5)

        g1 = summarize_critic_guidance(0.15, 0.05, human_q=0.75, human_u=0.04, policy_std=0.12)
        self.assertAlmostEqual(g1['delta_q'], 0.60, places=5)
        self.assertEqual(g1['hint'], 'Keep intervening')
        self.assertEqual(g1['status_level'], 'red')
        self.assertIn('dQ +0.600', g1['q_line'])
        self.assertIn('pol 0.050 hum 0.040 | Std 0.120', g1['u_line'])

        from hil_yam_wandb import EpisodeCharts
        charts = EpisodeCharts()
        c1 = charts.record(dict(success=True, reason='success', episode=dict(r=1.0, l=100, intervention_steps=20)))
        self.assertAlmostEqual(c1['intervention_rate'], 0.20, places=5)
        self.assertEqual(c1['cycle_time_steps'], 100)
        c2 = charts.record(dict(success=True, reason='success', episode=dict(r=1.0, l=60, intervention_steps=0)))
        self.assertAlmostEqual(c2['intervention_rate_20'], 0.10, places=5)
        self.assertAlmostEqual(c2['cycle_time_steps_20'], 80.0, places=5)
        self.assertAlmostEqual(c2['cycle_time_success_20'], 80.0, places=5)

        g2 = summarize_critic_guidance(0.40, 0.02, human_q=0.41, human_u=0.03)
        self.assertAlmostEqual(g2['delta_q'], 0.01, places=5)
        self.assertEqual(g2['hint'], 'Try hands-off')
        self.assertEqual(g2['status_level'], 'yellow')

        g3 = summarize_critic_guidance(0.45, 0.01, human_q=0.40, human_u=0.02)
        self.assertAlmostEqual(g3['delta_q'], -0.05, places=5)
        self.assertEqual(g3['hint'], 'Observe policy')
        self.assertEqual(g3['status_level'], 'green')

        g4 = summarize_critic_guidance(0.44, 0.008)
        self.assertEqual(g4['status_label'], 'POLICY CONFIDENT')
        self.assertEqual(g4['status_level'], 'green')

        g5 = summarize_critic_guidance(0.20, 0.11)
        self.assertEqual(g5['status_label'], 'HIGH UNCERTAINTY')
        self.assertEqual(g5['status_level'], 'red')

    def test_conservative_critic_losses_td_cql_calql_apl(self):
        import jax
        import jax.numpy as jnp
        from compare_hil_conservative import compute_mc_returns, make_conservative_critic_loss_fn

        rows = [dict(rewards=0.0), dict(rewards=0.0), dict(rewards=1.0)]
        compute_mc_returns(rows, [False, False, True], discount=0.9)
        self.assertAlmostEqual(float(rows[2]['mc']), 1.0, places=5)
        self.assertAlmostEqual(float(rows[1]['mc']), 0.9, places=5)
        self.assertAlmostEqual(float(rows[0]['mc']), 0.81, places=5)

        class FakeDist:
            def sample(self, seed):
                return jnp.zeros((4, 6), dtype=jnp.float32)

        class FakeAgent:
            config = dict(critic_subsample_size=None, critic_ensemble_size=2, discount=0.97, backup_entropy=False)

            def _compute_next_actions(self, batch, rng):
                return jnp.zeros((4, 6), dtype=jnp.float32), jnp.zeros((4,), dtype=jnp.float32)

            def forward_target_critic(self, obs, actions, rng=None):
                return jnp.full((2, 4), 0.5, dtype=jnp.float32)

            def forward_critic(self, obs, actions, rng=None, grad_params=None):
                base = jnp.mean(jnp.abs(actions), axis=-1)
                return jnp.stack([base, base + 0.1], axis=0)

            def forward_policy(self, obs, rng=None, train=False):
                return FakeDist()

        agent = FakeAgent()
        batch = dict(
            observations=jnp.zeros((4, 2)),
            next_observations=jnp.zeros((4, 2)),
            actions=jnp.zeros((4, 7)),
            rewards=jnp.array([0., 0., 1., 0.], dtype=jnp.float32),
            masks=jnp.array([1., 1., 0., 1.], dtype=jnp.float32),
            mc=jnp.array([0.8, 0.9, 1.0, 0.0], dtype=jnp.float32),
            is_demo=jnp.array([1., 1., 0., 0.], dtype=jnp.float32),
        )
        rng = jax.random.PRNGKey(0)
        losses = {}
        for method in ('TD', 'CQL', 'CALQL', 'APL'):
            fn = make_conservative_critic_loss_fn(method, cql_alpha=0.2, num_ood_actions=2)
            loss, info = fn(agent, batch, params=None, rng=rng)
            self.assertTrue(np.isfinite(float(loss)))
            losses[method] = (float(loss), float(info['cql_penalty']))
        self.assertEqual(losses['TD'][1], 0.0)
        self.assertGreater(losses['CALQL'][1], losses['CQL'][1])
        self.assertLess(losses['APL'][1], losses['CQL'][1])

