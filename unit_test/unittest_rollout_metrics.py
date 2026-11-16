import unittest
import numpy as np
from rollout_metrics import RolloutMetrics,summarize

class RolloutMetricTests(unittest.TestCase):
    def metric(self):return RolloutMetrics('r00_c00','train',[.2,.1,.032],.005,.009)
    def pose(self,z,x=.2):return np.array([x,.1,z,0,0,0,1.])
    def test_crossing_after_lift_is_recorded_once_without_best_frame_selection(self):
        m=self.metric();m.update(self.pose(.1),0);m.update(self.pose(.0599,.2001),1)
        self.assertTrue(m.preinsertion['valid']);self.assertAlmostEqual(m.preinsertion['xy_error_m'],.0001)
        m.update(self.pose(.058,.2),2);self.assertAlmostEqual(m.preinsertion['xy_error_m'],.0001)
    def test_initial_table_pose_does_not_count_as_preinsertion(self):
        m=self.metric();m.update(self.pose(.025),0);m.update(self.pose(.025),1)
        self.assertIsNone(m.preinsertion);self.assertFalse(m.lifted)
    def test_crossing_below_plane_is_marked_invalid_not_zero_error(self):
        m=self.metric();m.update(self.pose(.1),0);m.update(self.pose(.04),1)
        self.assertFalse(m.preinsertion['valid']);self.assertIsNone(m.preinsertion['xy_error_m'])
    def test_success_rate_denominator_excludes_pending_but_missing_alignment_stays_visible(self):
        rows=[dict(state='completed',task_success=False,lifted=True,insertion_success=False,preinsertion=None),dict(state='running')]
        s=summarize(rows);self.assertEqual(s['completed'],1);self.assertEqual(s['task_success_rate'],0.)
        self.assertEqual(s['preinsertion_missing'],1);self.assertIsNone(s['preinsertion_xy_mean_m'])
