"""CPU checks of Lab 2.1 API boundaries; not native PhysX certification."""
import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from env_yam import wxyz_to_xyzw, xyzw_to_wxyz, gravity_compensation, _WxyzIKBoundary, create_simulation
import env_config as cfg


class CompatibilityTests(unittest.TestCase):
    def test_replay_indexes_by_environment_instead_of_completion_order(self):
        from record_expert_data import replay_entries_by_env
        entries = [dict(env_id=i, file=f'episode_{i}') for i in (2, 1, 0, 3)]
        ordered = replay_entries_by_env(entries, 4)
        self.assertEqual([entry['file'] for entry in ordered], [f'episode_{i}' for i in range(4)])
        for invalid in (entries[:-1], entries + [entries[0]], [dict(env_id=4)]):
            with self.assertRaises(ValueError):
                replay_entries_by_env(invalid, 4)

    def test_position_settling_requires_full_window_and_detects_motion(self):
        from env_task import position_settling_rate
        for hz in (240, 480):
            for speed in (0., .01):
                history = []
                self.assertEqual(position_settling_rate(history, 0., [0., 0., 0.], .05), float('inf'))
                for tick in range(1, int(hz * .1) + 1):
                    t = tick / hz
                    rate = position_settling_rate(history, t, [speed*t, 0., 0.], .05)
                self.assertAlmostEqual(rate, speed)
                self.assertEqual(rate <= cfg.RELEASE_MAX_PEG_SPEED_M_S, speed == 0.)
                self.assertEqual(position_settling_rate(history, 0., [0., 0., 0.], .05), float('inf'))

    def test_vertical_correction_has_no_spurious_yaw_near_vertical(self):
        from env_expert import vertical_axis_correction
        for axis in ([0., 0., 1.], [1e-10, -1e-10, 1.], [.001, .002, 1.], [0., 0., -1.]):
            axis = np.asarray(axis) / np.linalg.norm(axis)
            correction = vertical_axis_correction(axis)
            np.testing.assert_allclose(correction.apply(axis), [0., 0., 1.], atol=1e-12)
            self.assertAlmostEqual(correction.magnitude(), np.arccos(np.clip(axis[2], -1., 1.)), places=8)
            self.assertAlmostEqual(correction.as_rotvec()[2], 0., places=12)

    def test_binary_sim_version_still_rejects_incompatible_runtime(self):
        from importlib.metadata import PackageNotFoundError
        module = ModuleType('isaacsim.core.version')
        module.get_version = lambda: ('6.0.0', '', '6', '0', '0', '', '', '')
        with patch('importlib.metadata.version', side_effect=PackageNotFoundError), patch.dict(
                sys.modules, {'isaacsim.core.version': module}):
            with self.assertRaisesRegex(RuntimeError, 'requires'):
                create_simulation('cuda:0')

    def test_shutdown_stops_physics_before_closing_kit(self):
        from env_yam import close_simulation
        calls = []
        sim = SimpleNamespace(stop=lambda: calls.append('stop'), clear_instance=lambda: calls.append('clear'))
        sim_module = ModuleType('isaaclab.sim')
        sim_module.SimulationContext = SimpleNamespace(instance=lambda: sim)
        package = ModuleType('isaaclab')
        package.sim = sim_module
        app = SimpleNamespace(close=lambda **kw: calls.append(('close', kw)))
        with patch.dict(sys.modules, {'isaaclab': package, 'isaaclab.sim': sim_module}):
            close_simulation(app)
        self.assertEqual(calls, ['clear', 'stop', ('close', {'wait_for_replicator': False})])

    def test_contact_settling_uses_displacement_envelope_not_solver_noise(self):
        from env_expert import GraspValidation
        for rate, should_settle in ((0., True), (.01, False)):
            expert = object.__new__(GraspValidation)
            expert.robot = SimpleNamespace(gripper_joint_indices=[6, 7])
            expert.time = 0.
            expert._joint_values = lambda *args: torch.tensor([expert.time * rate, -expert.time * rate])
            self.assertEqual(expert._finger_settling_rate(), float('inf'))
            for tick in range(1, 25):
                expert.time = tick / 240
                measured = expert._finger_settling_rate()
            self.assertEqual(measured <= cfg.CLOSE_MAX_FINGER_SPEED_M_S, should_settle)

    def test_scene_reset_restores_floating_root_pose_velocity_and_origin(self):
        import ast
        tree = ast.parse((cfg.PROJECT_ROOT/'env_yam.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='ParallelYamScene')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name=='reset')
        scope = dict(torch=torch, tensor=lambda value:value)
        exec(compile(ast.Module(body=[method],type_ignores=[]),'<scene reset>','exec'),scope)
        calls = {}
        def capture(name):
            return lambda **kw: calls.update({name:{k:v.clone() for k,v in kw.items()}})
        noop = lambda **kw:None
        root = torch.zeros(2,13)
        root[:,3] = 1.
        art = SimpleNamespace(is_fixed_base=False,
            data=SimpleNamespace(default_joint_pos=torch.zeros(2,8),default_root_state=root),
            reset=noop,write_root_pose_to_sim=capture('pose'),write_root_velocity_to_sim=capture('velocity'),
            write_joint_state_to_sim=noop,set_joint_position_target=noop,set_joint_velocity_target=noop,
            set_joint_effort_target=noop,write_joint_effort_limit_to_sim=noop)
        peg = SimpleNamespace(data=SimpleNamespace(default_root_state=root),reset=noop,
            write_root_pose_to_sim=noop,write_root_velocity_to_sim=noop)
        scene = SimpleNamespace(num_envs=2,sim=SimpleNamespace(device='cpu'),
            scene=SimpleNamespace(env_origins=torch.tensor([[0.,0.,0.],[2.,0.,0.]])),
            robot=SimpleNamespace(articulation=art,arm_joint_indices=list(range(6)),
                config=SimpleNamespace(gripper_effort_limit_sim=1.5,arm_effort_limit_sim=10.)),
            peg=peg,episode_count=torch.zeros(2,dtype=torch.long))
        scope['reset'](scene,[1])
        torch.testing.assert_close(calls['pose']['root_pose'],torch.tensor([[2.,0.,0.,1.,0.,0.,0.]]))
        torch.testing.assert_close(calls['velocity']['root_velocity'],torch.zeros(1,6))
        self.assertEqual(calls['pose']['env_ids'].tolist(),[1])
        self.assertEqual(scene.episode_count.tolist(),[0,1])

    def test_factory_uses_old_physx_config_and_rejects_unsupported_options(self):
        calls = []
        sim_module = ModuleType('isaaclab.sim')
        sim_module.PhysxCfg = lambda **kwargs: SimpleNamespace(**kwargs)
        sim_module.SimulationCfg = lambda **kwargs: SimpleNamespace(physics_prim_path='/physicsScene', **kwargs)
        sim_module.SimulationContext = lambda config: calls.append(config) or SimpleNamespace(cfg=config)
        sim_module.get_current_stage = lambda: None
        package = ModuleType('isaaclab')
        package.sim = sim_module
        pxr = ModuleType('pxr')
        pxr.PhysxSchema = SimpleNamespace(PhysxSceneAPI=SimpleNamespace(Get=lambda *args: SimpleNamespace()))
        with patch('env_yam.get_current_stage', return_value=None), patch.dict(sys.modules, {'isaaclab': package, 'isaaclab.sim': sim_module, 'pxr': pxr}), patch(
                'importlib.metadata.version', side_effect=lambda key: '4.5.0' if key == 'isaacsim' else '0.36.21'):
            sim = create_simulation('cuda:0')
            self.assertEqual(len(calls), 1)
            self.assertEqual(sim.cfg.device, 'cuda:0')
            self.assertEqual(sim.cfg.physx.min_position_iteration_count, cfg.SCENE_MIN_POSITION_ITERATIONS)
            self.assertEqual(sim.cfg.physx.max_velocity_iteration_count, cfg.SCENE_MAX_VELOCITY_ITERATIONS)
            with patch.object(cfg, 'SOLVE_ARTICULATION_CONTACT_LAST', True):
                with self.assertRaisesRegex(RuntimeError, 'unsupported'):
                    create_simulation('cuda:0')
        with patch('importlib.metadata.version', return_value='6.0.1.0'):
            with self.assertRaisesRegex(RuntimeError, 'requires'):
                create_simulation('cuda:0')

    def test_quaternion_roundtrip_and_identity(self):
        native = torch.tensor([[1., 0., 0., 0.], [.5, -.5, .5, -.5]])
        torch.testing.assert_close(xyzw_to_wxyz(wxyz_to_xyzw(native)), native)
        torch.testing.assert_close(wxyz_to_xyzw(native)[0], torch.tensor([0., 0., 0., 1.]))

    def test_ik_converts_both_target_and_measured_orientation(self):
        calls = {}
        backend = SimpleNamespace(
            set_command=lambda value: calls.update(target=value),
            compute=lambda p, q, j, v: calls.update(measured=q) or v,
            reset=lambda ids: calls.update(reset=ids))
        adapter = _WxyzIKBoundary(backend)
        pose = torch.tensor([[.1, .2, .3, 0., 0., 0., 1.]])
        adapter.set_command(pose)
        adapter.compute(pose[:, :3], pose[:, 3:], None, torch.zeros(1, 6))
        torch.testing.assert_close(calls['target'][:, 3:], torch.tensor([[1., 0., 0., 0.]]))
        torch.testing.assert_close(calls['measured'], calls['target'][:, 3:])
        torch.testing.assert_close(pose[:, 3:], torch.tensor([[0., 0., 0., 1.]]))
        adapter.reset([0])
        self.assertEqual(calls['reset'], [0])

    def test_gravity_root_columns_and_invalid_layout(self):
        for fixed, offset in ((True, 0), (False, 0), (False, 6)):
            force = torch.arange(8 + offset).reshape(1, -1)
            art = SimpleNamespace(num_joints=8, is_fixed_base=fixed,
                root_physx_view=SimpleNamespace(get_gravity_compensation_forces=lambda: force))
            torch.testing.assert_close(gravity_compensation(art), force[:, offset:])
        art.is_fixed_base = True
        with self.assertRaises(RuntimeError):
            gravity_compensation(art)

    def test_native_jacobian_com_shift_base_rotation_and_root_columns(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'robot_yam.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'YamRobot')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_ee_jacobian_base')
        namespace = dict(torch=torch)
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<Jacobian boundary>', 'exec'), namespace)
        math = ModuleType('isaaclab.utils.math')
        def apply(q, v):
            return torch.as_tensor(Rotation.from_quat(q.numpy()[:, [1, 2, 3, 0]]).apply(v.numpy()), dtype=v.dtype)
        math.quat_apply = apply
        math.quat_conjugate = lambda q: q * torch.tensor([1., -1., -1., -1.])
        rotation = torch.tensor([[np.sqrt(.5), 0., 0., np.sqrt(.5)]], dtype=torch.float32)
        with patch.dict(sys.modules, {'isaaclab.utils.math': math}):
            for fixed, root in ((True, 0), (False, 6)):
                raw = torch.zeros(1, 1 if fixed else 2, 6, 8 + root)
                raw[0, 0 if fixed else 1, 5, root] = 1.
                data = SimpleNamespace(root_quat_w=rotation,
                    body_quat_w=rotation[:, None, :].repeat(1, 2, 1),
                    com_pos_b=torch.tensor([[[0., 0., 0.], [.02, 0., 0.]]]))
                art = SimpleNamespace(data=data, is_fixed_base=fixed, num_joints=8,
                    root_physx_view=SimpleNamespace(get_jacobians=lambda: raw))
                robot = SimpleNamespace(articulation=art, tool_body_index=1,
                    arm_joint_indices=list(range(6)), _cartesian_anchor_checked=True,
                    config=SimpleNamespace(ee_position_in_gripper_m=[.12, 0., 0.]))
                actual = namespace['get_ee_jacobian_base'](robot)
                torch.testing.assert_close(actual[0, :, 0], torch.tensor([0., .1, 0., 0., 0., 1.]), atol=1e-6, rtol=1e-6)
                self.assertEqual(tuple(actual.shape), (1, 6, 6))
