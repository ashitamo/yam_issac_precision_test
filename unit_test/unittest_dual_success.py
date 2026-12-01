import unittest
import torch
from unittest_env_interface import EnvironmentInterfaceTests
from rollout_metrics import summarize
class DualSuccessTests(unittest.TestCase):
 def make(self,offset=0.,timeout=3.):
  env,scene=EnvironmentInterfaceTests().make_env(timeout=timeout);env.policy_success_hold_s=1.;env.policy_radial_tolerance_m=.00002;env.reset();scene.peg.data.root_pos_w[:]=scene.scene.env_origins+torch.tensor([.265+offset,.065,.025]);action=torch.zeros(2,7);action[:,6]=.007
  return env,scene,action
 def test_relaxed_only_does_not_stop_strict_observation_early(self):
  e,s,a=self.make(.0005,2.)
  for _ in range(100):e.step(a)
  self.assertTrue(e.policy_relaxed_success.all());self.assertFalse(e.policy_strict_success.any());self.assertFalse(bool(e.terminated.any()))
  for _ in range(100):e.step(a)
  self.assertTrue(bool(e.success.all()));self.assertTrue(bool(e.terminated.all()));self.assertFalse(bool(e.truncated.any()));self.assertFalse(e.policy_strict_success.any())
 def test_strict_can_succeed_after_relaxed(self):
  e,s,a=self.make(.0005)
  for _ in range(110):e.step(a)
  s.peg.data.root_pos_w[:]=s.scene.env_origins+torch.tensor([.265,.065,.025])
  for _ in range(99):e.step(a)
  self.assertFalse(e.policy_strict_success.any())
  e.step(a);self.assertTrue(e.policy_strict_success.all());self.assertTrue(bool(e.success.all()));self.assertTrue((e.policy_strict_success_time>e.policy_relaxed_success_time).all())
 def test_outside20um_fails_and_reset_clears_both(self):
  e,s,a=self.make(.0006,1.2)
  for _ in range(120):e.step(a)
  self.assertFalse(bool(e.success.any()));self.assertTrue(bool(e.truncated.all()))
  e.reset();self.assertFalse(e.policy_relaxed_success.any());self.assertFalse(e.policy_strict_success.any());self.assertTrue((e.policy_strict_seconds==0).all())
 def test_interruption_restarts_continuous_hold(self):
  e,s,a=self.make()
  for _ in range(60):e.step(a)
  s.peg.data.root_pos_w[:,0]+=.01;e.step(a);s.peg.data.root_pos_w[:,0]-=.01
  for _ in range(60):e.step(a)
  self.assertFalse(e.policy_relaxed_success.any());self.assertFalse(e.policy_strict_success.any())
 def test_legacy_unknown_strict_not_reported_as_failure(self):
  old=summarize([dict(state='completed',task_success=True,preinsertion=None)])
  self.assertEqual(old['success_rate'],1);self.assertIsNone(old['strict_success_rate'])

class SuccessPublicationTests(unittest.TestCase):
 def test_relaxed_and_strict_rates_are_independent_and_named(self):
  from tools.wandb_rollouts import public_metrics
  rows=[dict(state='completed',task_success=True,strict_success=False,preinsertion=None),dict(state='completed',task_success=True,strict_success=True,preinsertion=None)]
  metrics=summarize(rows);self.assertEqual(metrics['success_rate'],1.);self.assertEqual(metrics['strict_success_rate'],.5)
  values=public_metrics(dict(epoch=1,summary={'all':metrics,'train':metrics,'val':metrics}))
  self.assertEqual(values['all/success_rate'],1.);self.assertEqual(values['all/strict_success_rate'],.5)
  self.assertNotIn('all/task_success_rate',values)
