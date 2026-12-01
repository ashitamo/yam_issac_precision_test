import unittest,numpy as np
from rollout_metrics import RolloutMetrics,summarize
from rollout_contact import PegWorkpieceContacts
from types import SimpleNamespace
class ProgressTests(unittest.TestCase):
 def test_stages_are_latched_and_success_is_one(self):
  m=RolloutMetrics('r00_c00','train',[.2,.1,.032],.005,.009)
  m.update(np.array([.3,.1,.025,0,0,0,1]),0,workpiece_contact=False);self.assertEqual(m.row['progress'],0.)
  m.update(np.array([.3,.1,.1,0,0,0,1]),1);self.assertEqual(m.row['progress'],.33)
  m.update(np.array([.21,.1,.057,0,0,0,1]),2,workpiece_contact=True);self.assertEqual(m.row['progress'],.66)
  m.update(np.array([.3,.1,.025,0,0,0,1]),3);self.assertEqual(m.row['progress'],.66)
  m.finish(True,'success');self.assertEqual(m.row['progress'],1.)
  self.assertEqual(summarize([m.row])['progress'],1.)
 def test_contact_without_lift_also_counts(self):
  m=RolloutMetrics('r00_c00','train',[.2,.1,.032],.005,.009)
  m.update(np.array([.21,.1,.057,0,0,0,1]),0,workpiece_contact=True)
  self.assertEqual(m.row['progress'],.66)
 def test_legacy_missing_progress_is_not_fabricated(self):
  self.assertIsNone(summarize([dict(state='completed',task_success=True,preinsertion=None)])['progress'])
 def test_contact_filters_body_and_environment_and_lift(self):
  c=PegWorkpieceContacts.__new__(PegWorkpieceContacts);c.paths=['/env0','/env1'];c.touched=np.zeros(2,dtype=bool);c.lifted=lambda i:i==0;c._lost='lost';c._path=lambda x:x
  def event(a,b,kind='found'):c._on_contact([SimpleNamespace(type=kind,collider0=a,collider1=b)],[])
  event('/env0/Peg','/env0/Table');self.assertFalse(c.touched.any())
  event('/env0/Peg','/env1/Workpiece');self.assertFalse(c.touched.any())
  event('/env1/Peg','/env1/Workpiece');self.assertEqual(c.touched.tolist(),[False,True]);c.touched[:]=False
  event('/env0/Peg','/env0/Workpiece','lost');self.assertFalse(c.touched.any())
  event('/env0/Workpiece','/env0/Peg');self.assertEqual(c.touched.tolist(),[True,False])
