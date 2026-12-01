import unittest
import torch
from unittest_env_interface import EnvironmentInterfaceTests
from tools.wandb_rollouts import public_metrics,video_key

class PolicySuccessTests(unittest.TestCase):
    def make(self):
        env,scene=EnvironmentInterfaceTests().make_env(timeout=5.)
        env.policy_success_hold_s=1.;env.reset()
        # Vertical peg at bottom, inside the hole; closed gripper and no prior lift.
        scene.peg.data.root_pos_w[:]=scene.scene.env_origins+torch.tensor([.265,.065,.025])
        return env,scene
    def test_closed_gripper_bottom_requires_full_second(self):
        env,scene=self.make();action=torch.zeros(2,7);action[:,6]=.007
        for _ in range(99):env.step(action)
        self.assertFalse(bool(env.success.any()))
        env.step(action);self.assertTrue(bool(env.success.all()))
    def test_interruption_resets_hold_and_outside_hole_never_succeeds(self):
        env,scene=self.make();action=torch.zeros(2,7);action[:,6]=.007
        for _ in range(60):env.step(action)
        scene.peg.data.root_pos_w[:,0]+=.02
        env.step(action)
        self.assertTrue((env.settle_seconds==0).all())
        scene.peg.data.root_pos_w[:,0]-=.02
        for _ in range(60):env.step(action)
        self.assertFalse(bool(env.success.any()))
    def test_expert_default_still_requires_release(self):
        env,scene=self.make();del env.policy_success_hold_s;env.was_lifted[:]=True
        action=torch.zeros(2,7);action[:,6]=.007
        for _ in range(110):env.step(action)
        self.assertFalse(bool(env.success.any()))

class PublicNamesTests(unittest.TestCase):
    def test_groups_and_hidden_counts(self):
        row={'epoch':50,'summary':{g:{'total':n,'completed':n,'task_success_rate':0.} for g,n in [('all',9),('train',5),('val',4)]},'evaluation_wall_seconds':10}
        self.assertEqual(public_metrics(row),{'checkpoint_epoch':50,'all/success_rate':0.,'seen/success_rate':0.,'unseen/success_rate':0.,'charts/evaluation_seconds':10})
        self.assertEqual(video_key('r04_c12_overview_wrist.mp4'),'video/seen/r04_c12')
        self.assertEqual(video_key('r04_c13_overview_wrist.mp4'),'video/unseen/r04_c13')
