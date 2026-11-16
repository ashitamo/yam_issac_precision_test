"""Task completion versus geometry quality, and clearance-aware alignment."""
import unittest
import numpy as np
import env_config as cfg
from env_task import alignment_limits,insertion_release_ready,contact_gate_pass,release_ready
from rollout_metrics import RolloutMetrics

class AcceptanceWarningTests(unittest.TestCase):
    def test_alignment_relaxes_but_respects_smallest_effective_clearance(self):
        radius=.004992666880464469
        tight=alignment_limits(radius,.0098)
        self.assertGreater(tight['xy_m'],20e-6)
        self.assertAlmostEqual(tight['xy_m'],46.3334402322345e-6)
        self.assertGreater(tight['tilt_deg'],.05)
        self.assertLess(tight['tilt_deg'],.2)
        self.assertLessEqual(tight['xy_m']+cfg.INSERTION_SUCCESS_DEPTH_M*np.tan(np.radians(tight['tilt_deg'])),tight['effective_radial_clearance_m']+1e-12)
        loose=alignment_limits(radius,.0095)
        self.assertAlmostEqual(loose['xy_m'],100e-6)
        self.assertAlmostEqual(loose['tilt_deg'],.2)
        with self.assertRaises(ValueError):alignment_limits(.004,.0098)
    def test_historical_geometry_warning_does_not_block_depth_transition(self):
        geometry=dict(depth=.0305,radial_envelope=.00508,lowest_z=-.00008)
        self.assertFalse(contact_gate_pass(80e-6,80e-6))
        self.assertTrue(insertion_release_ready(geometry,.005))
        self.assertFalse(insertion_release_ready(dict(geometry,depth=.029),.005))
    def test_final_release_still_requires_inside_bottom_depth_opening_and_settling(self):
        self.assertTrue(release_ready(True,0.,0.,True,.032))
        self.assertFalse(release_ready(True,0.,.00953,True,.032))
        self.assertFalse(release_ready(True,0.,0.,False,.032))
        self.assertFalse(release_ready(False,0.,0.,True,.032))
    def test_rollout_insertion_can_succeed_with_retained_quality_warning(self):
        m=RolloutMetrics('r00_c00','train',[.2,.1,.032],.005,.009)
        m.update(np.array([.2,.1,.1,0,0,0,1.]),0)
        row=m.update(np.array([.2,.1,.026,0,0,0,1.]),1,radial=80e-6)
        self.assertTrue(row['insertion_success'])
        self.assertTrue(row['geometry_warning'])
