import tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from rollout_video import compose_frame,RolloutVideoRecorder
class VideoTests(unittest.TestCase):
 def test_overlay_does_not_change_policy_rgb_and_view_layout_is_correct(self):
  overview=np.full((360,640,3),30,np.uint8);wrist=np.full((360,640,3),210,np.uint8)
  combined=compose_frame(overview,wrist,'r00_c00',1.,.007,4)
  self.assertEqual(combined.shape,(360,1280,3));np.testing.assert_array_equal(wrist,np.full_like(wrist,210));np.testing.assert_array_equal(overview,np.full_like(overview,30))
  np.testing.assert_array_equal(combined[50:,:640],overview[50:]);np.testing.assert_array_equal(combined[50:,640:],wrist[50:])
 def test_each_environment_closes_once_and_stops_receiving_frames_when_done(self):
  class Writer:
   def __init__(self):self.frames=[];self.closes=0
   def append_data(self,frame):self.frames.append(frame.copy())
   def close(self):self.closes+=1
  writers=[Writer(),Writer()];images=np.full((2,360,640,3),100,np.uint8)
  with tempfile.TemporaryDirectory() as directory,patch('imageio.v2.get_writer',side_effect=writers):
   v=RolloutVideoRecorder(Path(directory),['r00_c00','r05_c06'],4)
   v.append(images,images,[0,0],[.007,.007],[False,False]);v.append(images,images,[1/30,1/30],[.007,.007],[True,False]);v.append(images,images,[2/30,2/30],[.007,.007],[True,True]);v.close();v.close()
   self.assertEqual(v.counts,[2,3]);self.assertEqual([w.closes for w in writers],[1,1]);self.assertEqual([x['grid_id'] for x in v.metadata()],['r00_c00','r05_c06'])
 def test_duplicate_grid_names_cannot_open_two_writers_on_one_file(self):
  with tempfile.TemporaryDirectory() as directory,patch('imageio.v2.get_writer') as writer:
   with self.assertRaisesRegex(ValueError,'unique'):RolloutVideoRecorder(directory,['r00_c00','r00_c00'],4)
   writer.assert_not_called()
if __name__=='__main__':unittest.main()
