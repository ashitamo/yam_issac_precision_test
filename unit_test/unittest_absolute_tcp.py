"""Absolute setpoints, explicit legacy boundary, official reset, and v2 recordings."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import h5py
from env_yam import CartesianYamEnv, DeltaCartesianYamEnv
from env_dataset import EpisodeRecorder
from unittest_cartesian import HoldingIK
from unittest_env_interface import FakeScene, load_environment_class
from unittest_recorder import state, frame


class AbsoluteTcpTests(unittest.TestCase):
    def test_replay_orientation_metric_handles_sign_and_small_angles(self):
        from test_replay_dataset import orientation_difference_rad
        q = np.array([0.,0.,0.,1.])
        self.assertEqual(orientation_difference_rad(q,-q),0.)
        self.assertAlmostEqual(orientation_difference_rad(q,[0.,0.,np.sqrt(.5),np.sqrt(.5)]),np.pi/2)
        self.assertAlmostEqual(orientation_difference_rad(q,[1e-8,0.,0.,1.]),2e-8)

    def make_env(self):
        scene = FakeScene(1/240)
        low = load_environment_class()(scene, control_period_s=1/240)
        calls = []
        scene.sim.reset = lambda **kw: calls.append(kw)
        ik = HoldingIK()
        env = CartesianYamEnv(low, controller=ik, jacobian_provider=lambda: torch.eye(6).expand(2, -1, -1))
        env.reset()
        return env, scene, ik, calls

    def action(self):
        return torch.tensor([[.3, .1, .2, 0., 0., 0., 1., .02]]).repeat(2, 1)

    def test_same_absolute_action_is_independent_of_measured_position(self):
        env, scene, ik, _ = self.make_env()
        action = self.action()
        env.step(action)
        scene.robot.get_ee_pose_base = lambda i: (np.array([.4, -.2, .3]), __import__('scipy').spatial.transform.Rotation.identity())
        env.step(action)
        torch.testing.assert_close(ik.commands[0], ik.commands[1])
        torch.testing.assert_close(ik.commands[0], action[:, :7])
        self.assertNotEqual(env.ACTION_SCHEMA, DeltaCartesianYamEnv.ACTION_SCHEMA)

    def test_official_reset_reinitializes_and_partial_state_reset_is_explicit(self):
        env, _, _, calls = self.make_env()
        env.step(self.action())
        env.reset()
        self.assertEqual(calls, [dict(soft=False)])
        with self.assertRaises(ValueError):
            env.reset([0])
        env.reset([0], reset_mode='state')
        self.assertEqual(len(calls), 1)

    def test_invalid_delta_units_and_quaternions_are_rejected(self):
        env, _, _, _ = self.make_env()
        for invalid in (torch.zeros(2, 7), torch.zeros(2, 8), self.action()*float('nan')):
            with self.assertRaises(ValueError):
                env.step(invalid)
        action = self.action()
        action[:, 0] = 300.
        with self.assertRaises(ValueError):
            env.step(action)
        action = self.action()
        flipped = action.clone()
        flipped[:, 3:7] *= -1
        torch.testing.assert_close(env._validate(action), env._validate(flipped))
        generator = torch.Generator().manual_seed(7)
        for _ in range(100):
            action = self.action()
            q = torch.randn(2,4,generator=generator)
            action[:,3:7] = q/q.norm(dim=1,keepdim=True)*1.0005
            accepted = env._validate(action)
            self.assertTrue(torch.equal(accepted, env._validate(accepted)))

    def test_v2_records_absolute_actions_and_actual_servo_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'episode.hdf5'
            writer = EpisodeRecorder(path, dict(action_schema=CartesianYamEnv.ACTION_SCHEMA))
            writer.begin(state(0.), frame(0., 1))
            action = np.array([.3, 0., .1, 0., 0., 0., 1., .02])
            wrong_target = action[:7].copy()
            wrong_target[0] += 6e-8
            with self.assertRaises(ValueError):
                writer.append(action, wrong_target, state(1/30), frame(1/30, 2),
                    servo_actions=np.zeros((8,7)), servo_timestamps=np.arange(8)/240,
                    servo_joint_positions=np.zeros((8,6)), terminated=True, truncated=False, reward=1.)
            writer.append(action, action[:7], state(1/30), frame(1/30, 2),
                servo_actions=np.zeros((8, 7)), servo_timestamps=np.arange(8)/240,
                servo_joint_positions=np.zeros((8, 6)),
                servo_native_targets=np.zeros((8, 8)), servo_feedforwards=np.ones((8, 6)),
                servo_drive_limits=np.ones((8, 6))*9., terminated=True, truncated=False, reward=1.)
            writer.finish(success=True, reason='success')
            with h5py.File(path) as file:
                self.assertEqual(file.attrs['schema_version'], 'yam_absolute_tcp_rgbd_v2')
                self.assertNotIn('actions/cartesian', file)
                np.testing.assert_array_equal(file['actions/tcp_pose_absolute'][0], action.astype(np.float32))
                self.assertEqual(file['servo/native_joint_position_targets'].shape, (8, 8))
                self.assertEqual(file['servo/feedforward_effort'].shape, (8, 6))
                self.assertEqual(len(file['obs/ee_pose_base']), 2)

    def test_native_replay_preserves_commands_and_total_motor_budget(self):
        env, scene, _, _ = self.make_env()
        scene.robot.config.arm_effort_limit_sim = 10.
        art = scene.robot.articulation
        received = {}
        art.set_joint_effort_target = lambda target: received.update(effort=target.clone())
        art.write_joint_effort_limit_to_sim = lambda limits, joint_ids: received.update(limits=limits.clone())
        targets = torch.zeros(2, 8)
        targets[:, :6] = .1
        targets[:, 6:] = -(.02 + scene.robot.config.gripper_contact_overlap_m)/2
        ff, caps = torch.ones(2, 6), torch.ones(2, 6)*9.
        action = torch.cat([targets[:, :6], torch.ones(2, 1)*.02], dim=1)
        env.env.step(action, native_commands=(targets, ff, caps))
        torch.testing.assert_close(art.data.joint_pos_target, targets)
        torch.testing.assert_close(received['effort'][:, :6], ff)
        torch.testing.assert_close(received['limits'], caps)
        before = scene.calls
        with self.assertRaises(ValueError):
            env.env.step(action, native_commands=(targets, ff, caps+.1))
        self.assertEqual(scene.calls, before)
