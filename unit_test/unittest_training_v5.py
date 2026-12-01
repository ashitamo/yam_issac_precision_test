import tempfile,unittest
from pathlib import Path
import numpy as np
from dataset_pose_v3 import PoseDataset,PoseNormalizer
from unittest_splits_loader import write_batch

class TrainingV5Tests(unittest.TestCase):
    def test_official_dp_time_alignment_and_boundary_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=write_batch(Path(temp),'data',[('r08_c08',0.,True)])
            ds=PoseDataset(directory,split='train',clearance_mm=.5,require_full_coverage=False,observation_horizon=2,action_horizon=4,action_alignment='official_dp')
            item=ds[1]
            np.testing.assert_allclose(item['actions'][:,0],[.3,.301,.302,.303],atol=1e-6)
            np.testing.assert_allclose(item['action_timestamp_s'][1],item['observation_timestamp_s'][-1])
            self.assertEqual(ds[0]['action_valid'].tolist(),[False,True,True,True])
            self.assertEqual(ds[-1]['action_valid'].tolist(),[True,True,False,False])
    def test_physical_scaling_identity_rotation_and_inverse(self):
        stats=dict(schema='yam_pose10_normalization_v3',fitted_split='train',physical_bounds={'min':[0.,-.25,0.]+[-1.]*6+[0.], 'max':[.5,.3,.3]+[1.]*6+[.093961]})
        for key in ('state','action'):stats[key]=dict(mean=[0.]*10,std=[1.]*10,min=[0.]*10,max=[1.]*10)
        norm=PoseNormalizer(stats,'physical');x=np.array([[.3,.1,.14,.0001,1.,0.,1.,.0002,0.,.06]])
        y=norm.transform(x,'state');np.testing.assert_allclose(y[:,3:9],x[:,3:9],atol=1e-8);np.testing.assert_allclose(norm.inverse(y,'state'),x,atol=1e-7)

if __name__=='__main__':unittest.main()
