"""Pose10 conversion and common two-frame learning observations."""
import tempfile,unittest
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from pose_repr import pose8_to_10,pose10_to_8
from dataset_pose_v3 import PoseDataset,PoseNormalizer
from unittest_splits_loader import write_batch

class PoseV3Tests(unittest.TestCase):
    def test_rotation_roundtrip_and_quaternion_sign_invariance(self):
        q=Rotation.random(32,random_state=9).as_quat()
        x=np.concatenate([np.ones((32,3))*.1,q,np.ones((32,1))*.02],axis=-1)
        encoded=pose8_to_10(x);y=pose10_to_8(encoded)
        np.testing.assert_allclose(y[:,:3],x[:,:3],atol=1e-6)
        error=(Rotation.from_quat(y[:,3:7]).inv()*Rotation.from_quat(q)).magnitude()
        self.assertLess(error.max(),1e-6)
        x[:,3:7]*=-1;np.testing.assert_allclose(pose8_to_10(x),encoded,atol=1e-6)
        np.testing.assert_allclose(encoded[:,3:9],Rotation.from_quat(q).as_matrix()[:,:2,:].reshape(-1,6),atol=1e-6)
    def test_degenerate_rotation_is_rejected(self):
        x=np.zeros((1,10))
        with self.assertRaises(ValueError):pose10_to_8(x)
        x[:,3]=1;x[:,6]=1
        with self.assertRaises(ValueError):pose10_to_8(x)
    def test_dataset_uses_measured_tcp_not_joint_positions_and_train_only_stats(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=write_batch(Path(temp),'data',[('r08_c08',0.,True),('r08_c09',.5,True)])
            for p in directory.glob('*.hdf5'):
                with h5py.File(p,'r+') as f:
                    n=len(f['obs/ee_pose_base']);pose=np.zeros((n,7));pose[:,:3]=[.3,.1,.14];pose[:,6]=1;pose[-1,0]=999
                    f['obs/ee_pose_base'][:]=pose
            options=dict(clearance_mm=.5,require_full_coverage=False,observation_horizon=2,action_horizon=16)
            data=PoseDataset([directory],split='train',**options);item=data[0]
            self.assertEqual(tuple(item['observations']['rgb'].shape),(2,3,180,320))
            self.assertEqual(tuple(item['observations']['state'].shape),(2,10))
            self.assertEqual(tuple(item['actions'].shape),(16,10))
            np.testing.assert_allclose(item['observations']['state'][:,:3],[[.3,.1,.14]]*2,atol=1e-6)
            norm=PoseNormalizer.fit(data)
            self.assertEqual(norm.stats['state']['count'],4)
            self.assertLess(norm.stats['state']['max'][0],1.)
            data.normalizer=norm;self.assertTrue(np.isfinite(data[0]['actions']).all())
            val=PoseDataset([directory],split='val',**options)
            with self.assertRaises(ValueError):PoseNormalizer.fit(val)
