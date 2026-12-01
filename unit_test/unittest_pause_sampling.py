import unittest
import numpy as np
from pause_sampling import pause_weights

class PauseSamplingTests(unittest.TestCase):
    def make(self):
        actions=np.zeros((40,8));actions[:,6]=1
        return actions,np.arange(40)/30
    def test_protect_grasp_and_release(self):
        a,t=self.make()
        for stage in ('close','release'):
            np.testing.assert_array_equal(pause_weights(a,t,[stage]*40),np.ones(40))
    def test_preserves_chronology_and_actions(self):
        a,t=self.make();before=a.copy();clock=t.copy();w=pause_weights(a,t,['transfer']*40)
        self.assertAlmostEqual(w[0],.25);self.assertEqual(w[-1],1)
        np.testing.assert_array_equal(a,before);np.testing.assert_array_equal(t,clock)
        a[:,0]=np.arange(40)*.001
        np.testing.assert_array_equal(pause_weights(a,t,['transfer']*40),np.ones(40))
    def test_reject_nonmonotonic_clock(self):
        a,t=self.make();t[4]=t[3]
        with self.assertRaises(ValueError):pause_weights(a,t,['transfer']*40)

if __name__=='__main__':unittest.main()
