import copy,unittest,torch
from policies.precision import protect_output_head
from training_precision import configure_precision
class PrecisionTests(unittest.TestCase):
 def test_fp32_projection_keeps_keys_and_master_gradients_under_autocast(self):
  for head,x in [(torch.nn.Linear(8,10),torch.randn(2,8)),(torch.nn.Conv1d(8,10,1),torch.randn(2,8,16))]:
   original=set(head.state_dict());protect_output_head(head)
   with torch.autocast('cpu',dtype=torch.bfloat16):y=head(x.to(torch.bfloat16))
   self.assertEqual(y.dtype,torch.float32);y.square().mean().backward()
   self.assertTrue(torch.isfinite(head.weight.grad).all());self.assertEqual(set(head.state_dict()),original)
   ema=copy.deepcopy(head);before=ema.weight.detach().clone()
   with torch.no_grad():head.weight.add_(1)
   torch.testing.assert_close(ema.weight,before)
 def test_accelerated_mode_is_not_silently_enabled_on_cpu(self):
  configure_precision('fp32','cpu')
  for mode in ('tf32','bf16'):
   with self.assertRaises(ValueError):configure_precision(mode,'cpu')

class RuntimeTests(unittest.TestCase):
 def test_runtime_profiles_are_explicit_and_conflicts_rejected(self):
  from simulation_runtime import resolve_runtime
  self.assertEqual(resolve_runtime('fast_cpu16','cuda:0'),('cpu',16))
  self.assertEqual(resolve_runtime(None,'cuda:1'),('cuda:1',None))
  self.assertEqual(resolve_runtime('reference_gpu192','cuda:1'),('cuda:1',192))
  with self.assertRaises(ValueError):resolve_runtime('fast_cpu16','cpu',32)

class LeanRuntimeTests(unittest.TestCase):
 def test_fast_path_preserves_physics_terminal_snapshot_and_default_traces(self):
  from unittest_env_interface import FakeScene,load_environment_class
  from unittest_cartesian import HoldingIK
  from env_yam import DeltaCartesianYamEnv
  runs=[]
  for lean in (False,True):
   scene=FakeScene(1/480);low=load_environment_class()(scene,control_period_s=1/240,max_episode_seconds=.004)
   env=DeltaCartesianYamEnv(low,controller=HoldingIK(),jacobian_provider=lambda:torch.eye(6).expand(2,-1,-1))
   low.include_diagnostics=not lean;low.lean_step=lean;env.capture_servo_trace=not lean
   env.reset();obs,reward,term,trunc,info=env.step(torch.zeros(2,7));runs.append((scene,obs,reward,term,trunc,info))
   self.assertEqual(info['servo_trace_captured'],not lean)
   self.assertEqual('servo_joint_actions' in info,not lean)
   self.assertIn('ee_pose_base',info['final_observation'][0])
  a,b=runs;self.assertEqual(a[0].calls,b[0].calls)
  for index in (2,3,4):torch.testing.assert_close(a[index],b[index])
  for key in ('ee_pose_base','joint_position','gripper_opening','episode_time_s'):
   torch.testing.assert_close(a[1][key],b[1][key])

if __name__=='__main__':unittest.main()
