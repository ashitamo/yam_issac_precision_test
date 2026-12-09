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
