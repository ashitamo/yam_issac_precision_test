import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
import numpy as np
from train_policy import learning_rate_factor
from rollout_video import RolloutVideoRecorder
from tools.run_policy_rollouts import process
from grid_splits import load_manifest,digest
class Scratch100Tests(unittest.TestCase):
 def test_warmup_and_cosine_endpoints(self):
  self.assertEqual(learning_rate_factor(0,10000,500),1/500)
  self.assertEqual(learning_rate_factor(499,10000,500),1)
  self.assertEqual(learning_rate_factor(500,10000,500),1)
  self.assertLess(learning_rate_factor(501,10000,500),1)
  self.assertEqual(learning_rate_factor(10000,10000,500),0)
  self.assertEqual(learning_rate_factor(0,10000,0),1)
  with self.assertRaises(ValueError):learning_rate_factor(0,20,500)
 def test_recorder_only_creates_requested_writers(self):
  images=np.zeros((3,360,640,3),np.uint8)
  with tempfile.TemporaryDirectory() as tmp,patch('imageio.v2.get_writer') as writer:
   v=RolloutVideoRecorder(tmp,['r00_c00','r00_c01','r00_c02'],4,record_grid_ids=['r00_c01'])
   v.append(images,images,[0]*3,[.01]*3,[False]*3);v.close()
   self.assertEqual(writer.call_count,1);self.assertEqual(v.counts,[0,1,0]);self.assertEqual([m['grid_id'] for m in v.metadata()],['r00_c01'])
 def test_seventeen_positions_nine_videos_two_batches(self):
  cfg=json.loads(Path('configs/dp_pose_v6_scratch100_c0p50.json').read_text())['training'];ids=cfg['rollout_grid_ids'];video=cfg['rollout_video_grid_ids'];split=load_manifest()
  self.assertEqual(len(ids),17);self.assertEqual(len(set(ids)),17);self.assertEqual(ids[:9],video)
  self.assertEqual(len(set(ids)&set(split['groups']['train'])),9)
  self.assertEqual(len(set(ids)&set(split['groups']['val'])),8)
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);request=root/'rollout_requests/epoch_015.json';request.parent.mkdir();cp=root/'epoch_015.pt';cp.write_bytes(b'checkpoint')
   request.write_text(json.dumps(dict(schema='yam_rollout_request_v2',scope='development_subset',runtime_profile='fast_cpu16',execution_horizon=4,record_video=True,video_grid_ids=video,grid_ids=ids,checkpoint=str(cp),split_manifest_sha256=digest(split))))
   args=SimpleNamespace(batch_envs=9,infra_attempts=1,device='cuda:0',min_free_mib=1,scope='development_subset',wandb=False)
   batches=[]
   def worker(checkpoint,out,batch,args,stop):
    batches.append(batch)
    self.assertEqual(args.video_grid_ids,video)
    return [dict(grid_id=g,group='train' if g in split['groups']['train'] else 'val',state='completed',task_success=False,progress=.33,preinsertion=None) for g in batch]
   with patch('tools.run_policy_rollouts.ROOT',root),patch('tools.run_policy_rollouts.free_memory',return_value=20000),patch('tools.run_policy_rollouts.worker',side_effect=worker):process(request,args)
   self.assertEqual([len(b) for b in batches],[9,8]);self.assertEqual(json.loads(request.read_text())['state'],'completed')
