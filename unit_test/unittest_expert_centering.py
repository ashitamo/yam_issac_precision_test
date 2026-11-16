import unittest,numpy as np
import env_config as cfg
from env_expert import insertion_centering_offset,insertion_center_margin
from env_task import peg_geometry,insertion_release_ready
class CenteringTests(unittest.TestCase):
 def test_lateral_correction_moves_toward_centre_with_bounded_step_and_no_z_motion(self):
  prior=np.zeros(3);tip=np.array([.00009,0.,.001]);axis=np.array([0.,0.,1.]);top=np.array([0.,0.,.032])
  actual=insertion_centering_offset(prior,tip,axis,top)
  self.assertLess(actual[0],0);self.assertLessEqual(np.linalg.norm(actual),cfg.INSERTION_CENTERING_STEP_M+1e-12)
  self.assertEqual(actual[2],0);np.testing.assert_array_equal(prior,np.zeros(3))
  offset=np.zeros(3)
  for _ in range(1000):offset=insertion_centering_offset(offset,tip,axis,top)
  self.assertLessEqual(np.linalg.norm(offset),cfg.INSERTION_CENTERING_LIMIT_M+1e-12)
 def test_release_requires_margin_while_task_depth_acceptance_is_unchanged(self):
  radius=.00499266688;diam=.0098;top=np.array([0.,0.,.032])
  for x,expected in ((0.,True),(.00009,False)):
   geometry=peg_geometry(np.array([x,0.,.0251]),[0,0,1],top,radius,diam)
   self.assertTrue(geometry['geometry_inside']);self.assertTrue(insertion_release_ready(geometry,radius))
   self.assertEqual(insertion_center_margin(geometry,radius,diam),expected)
if __name__=='__main__':unittest.main()
