import json,tempfile,unittest
from pathlib import Path
import h5py,numpy as np,torch
from dataset_state_v4 import StateDataset,StateNormalizer
from dataset_pose_v3 import PoseDataset
from state_repr_v4 import encode_state22,STATE_REPRESENTATION
from unittest_splits_loader import write_batch
from unittest_training import configuration
from policies.models import build_policy
from policies.inference import PolicyInference
class State22Tests(unittest.TestCase):
 def fixture(self,root):
  directory=write_batch(root,'data',[('r08_c08',0.,True),('r08_c09',.1,True)])
  for p in directory.glob('*.hdf5'):
   with h5py.File(p,'r+') as f:
    meta=json.loads(f.attrs['metadata_json']);n=len(f['obs/ee_pose_base']);f['privileged/hole_position_base'][:]=np.tile(meta['initial_state']['privileged']['hole_position_base'],(n,1));peg=f['privileged/peg_pose_base'][:];peg[:,0]=.30+np.arange(n)*.001;peg[-1,0]=999.;f['privileged/peg_pose_base'][:]=peg
  return directory
 def test_layout_padding_causality_and_train_only_normalization(self):
  with tempfile.TemporaryDirectory() as tmp:
   directory=self.fixture(Path(tmp));opts=dict(clearance_mm=.5,require_full_coverage=False,observation_horizon=2,action_horizon=4)
   ds=StateDataset(directory,split='train',**opts);item=ds[0]
   self.assertEqual(item['observations']['state'].shape,(2,22));self.assertEqual(item['actions'].shape,(4,10))
   np.testing.assert_array_equal(item['observations']['state'][0],item['observations']['state'][1])
   np.testing.assert_allclose(item['observations']['state'][:,10:13],[[.265,.065,.032]]*2,atol=1e-6)
   np.testing.assert_allclose(ds[1]['observations']['state'][:,13],[.30,.301],atol=1e-6)
   norm=StateNormalizer.fit(ds);self.assertLess(norm.stats['state']['max'][13],1.)
   x=item['observations']['state'].numpy();y=norm.transform(x,'state');np.testing.assert_allclose(norm.inverse(y,'state'),x,atol=1e-7)
   for sl in (slice(3,9),slice(16,22)):np.testing.assert_array_equal(y[:,sl],x[:,sl])
   val=StateDataset(directory,split='val',normalizer=norm,**opts)
   with self.assertRaises(ValueError):StateNormalizer.fit(val)
   old=PoseDataset(directory,split='train',**opts)
   with self.assertRaisesRegex(ValueError,'contract mismatch'):norm.check(old.audit)
 def test_both_official_models_train_and_checkpoint_inference_accept22(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);directory=self.fixture(root);ds=StateDataset(directory,split='train',clearance_mm=.5,require_full_coverage=False,observation_horizon=2,action_horizon=8);norm=StateNormalizer.fit(ds)
   for algorithm in ('act','dp'):
    cfg=configuration(algorithm);cfg['model'].update(state_dim=22,action_dim=10,state_representation=STATE_REPRESENTATION,act_use_observation_history=True,action_alignment='official_dp' if algorithm=='dp' else 'future');cfg['training']['normalization']='physical'
    model=build_policy(cfg['model']);batch=dict(observations={'rgb':torch.rand(2,2,3,24,32),'state':torch.rand(2,2,22)},actions=torch.rand(2,8,10),action_valid=torch.ones(2,8,dtype=torch.bool),is_pad=torch.zeros(2,8,dtype=torch.bool));values=model.loss(batch);values['loss'].backward();self.assertTrue(torch.isfinite(values['loss']))
    cp=root/(algorithm+'.pt');meta=json.loads((directory/'environment_config.json').read_text());torch.save(dict(schema='yam_policy_checkpoint_v1',config=cfg,model=model.state_dict(),ema=None,normalization=norm.stats,collection_metadata=meta),cp)
    infer=PolicyInference(cp);item=ds[0];obs={k:item['observations'][k][None] for k in ('rgb','state')};_,action=infer.predict(obs)
    self.assertEqual(action.shape,(1,7 if algorithm=='dp' else 8,8));self.assertTrue(np.isfinite(action).all())
 def test_wrong_shape_or_peg_quaternion_rejected(self):
  tcp=np.array([[.3,0,.14,0,0,0,1,.02]])
  with self.assertRaises(ValueError):encode_state22(tcp,np.zeros((1,3)),np.zeros((1,7)))
