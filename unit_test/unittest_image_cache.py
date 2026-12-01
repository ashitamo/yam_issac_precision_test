import json,tempfile,unittest
from pathlib import Path
import numpy as np
from grid_splits import digest
from training_image_cache import build_episode,SCHEMA,load_cache
from dataset_pose_v3 import PoseDataset
from unittest_splits_loader import write_batch

class ImageCacheTests(unittest.TestCase):
    def test_bit_exact_learning_windows_and_both_action_alignments(self):
        import h5py
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=write_batch(root,'original',[('r08_c08',0.,True)])
            # Nonzero random pixels exercise floating point resize, not only zeros.
            with h5py.File(source/'episode_0.hdf5','r+') as f:f['obs/images/rgb'][:]=np.random.default_rng(3).integers(0,256,f['obs/images/rgb'].shape,dtype=np.uint8)
            cache=root/'cache';cache.mkdir();entry=build_episode(source/'episode_0.hdf5',cache)
            (cache/'manifest.json').write_text(json.dumps(dict(schema=SCHEMA,state='completed',episodes={entry['source']:entry})))
            for alignment in ('future','official_dp'):
                args=dict(split='train',clearance_mm=.5,require_full_coverage=False,observation_horizon=2,action_horizon=4,action_alignment=alignment)
                original=PoseDataset(source,**args);cached=PoseDataset(source,image_cache_dir=cache,**args)
                for i in (0,1,-1):
                    left,right=original[i],cached[i]
                    for key in ('actions','action_valid','is_pad','observation_timestamp_s','action_timestamp_s'):
                        np.testing.assert_array_equal(left[key],right[key])
                    for key in ('rgb','state'):np.testing.assert_array_equal(left['observations'][key],right['observations'][key])
            with (cache/entry['file']).open('ab') as f:f.write(b'changed')
            with self.assertRaisesRegex(ValueError,'Cache file changed'):load_cache(cache,original.episodes)

if __name__=='__main__':unittest.main()
