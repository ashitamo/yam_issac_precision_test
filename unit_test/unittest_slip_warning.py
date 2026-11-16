"""Warning-only hold displacement and safe fixed grid-center start."""
import contextlib
import io
import unittest
import numpy as np
import env_config as cfg
from env_expert import GraspValidation
from env_workspace_grid import grid_center_initial_configuration,YamKinematics

class SlipWarningTests(unittest.TestCase):
    def test_warning_is_recorded_once_per_stage_without_finishing_episode(self):
        e=object.__new__(GraspValidation)
        e.max_hold_slip=.0021;e.hold_slip_warnings=[];e.time=4.;e.finished=False
        with contextlib.redirect_stdout(io.StringIO()):
            e._warn_hold_slip('align');e._warn_hold_slip('align')
        self.assertFalse(e.finished)
        self.assertEqual(len(e.hold_slip_warnings),1)
        self.assertEqual(e.hold_slip_warnings[0]['policy'],'warning_only')
        self.assertEqual(e.hold_slip_warnings[0]['relative_displacement_m'],.0021)
        self.assertEqual(e.hold_slip_warnings[0]['threshold_m'],cfg.MAX_HOLD_SLIP_M)

    def test_below_or_at_threshold_does_not_warn(self):
        e=object.__new__(GraspValidation);e.hold_slip_warnings=[]
        for distance in (0.,.001,cfg.MAX_HOLD_SLIP_M):
            e.max_hold_slip=distance;e._warn_hold_slip('transfer')
        self.assertEqual(e.hold_slip_warnings,[])

    def test_central_initial_pose_is_reachable_within_joint_limits(self):
        result=grid_center_initial_configuration()
        self.assertTrue(result['reachable'])
        self.assertLess(result['position_error_m'],1e-4)
        self.assertLess(result['orientation_error_deg'],.05)
        self.assertEqual(result['target_base_m'],[*cfg.GRID_CENTER_XY_M,cfg.GRASP_APPROACH_Z_M])
        model=YamKinematics(cfg.PROJECT_ROOT/'assets/yam_robot_with_gripper/config/cumotion/yam.urdf')
        self.assertTrue(np.all(np.array(result['q'])>model.lower))
        self.assertTrue(np.all(np.array(result['q'])<model.upper))
