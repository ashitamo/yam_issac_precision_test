"""Optional observation-only rollout cameras and per-environment MP4 recording."""
from pathlib import Path
import numpy as np

def compose_frame(overview,wrist,grid_id,time_s,opening_m,chunk,ended=False,algorithm="DP"):
    import cv2
    if overview.shape!=wrist.shape or overview.dtype!=np.uint8 or wrist.dtype!=np.uint8:
        raise ValueError('Video views require matching RGB uint8 images')
    frame=np.concatenate([overview,wrist],axis=1).copy();height,width=wrist.shape[:2]
    cv2.rectangle(frame,(0,0),(2*width-1,45),(12,12,12),-1)
    text=f'{grid_id} | {algorithm.upper()} chunk={chunk} | t={time_s:.2f}s | command opening={opening_m*1000:.2f}mm'
    if ended:text+=' | END'
    cv2.putText(frame,text,(10,19),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    for x,label in ((10,'OVERVIEW'),(width+10,'WRIST RGB')):
        cv2.putText(frame,label,(x,39),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
    return frame

class OverviewCamera:
    def __init__(self,scene):
        from isaaclab.sensors import Camera,CameraCfg
        import isaaclab.sim as sim_utils
        self.scene=scene;self.paths=[p+'/RolloutOverview' for p in scene.scene.env_prim_paths]
        self.camera=Camera(CameraCfg(prim_path='/World/envs/env_.*/RolloutOverview',width=640,height=360,
            update_period=0.,data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(focal_length=18.,horizontal_aperture=24.,clipping_range=(.01,20.))))
        self.indices=None;self.timestamp=None
    def initialize_view(self):
        import torch
        import env_config as cfg
        from env_dataset import WristCamera
        view=list(self.camera._view.prim_paths)
        self.indices=WristCamera.match_camera_order(self.paths,view)
        order=[self.paths.index(p) for p in view]
        origins=self.scene.scene.env_origins[order].to(self.camera.device)
        eyes=origins+torch.tensor(cfg.OVERVIEW_EYE_M,device=self.camera.device)
        targets=origins+torch.tensor(cfg.OVERVIEW_TARGET_M,device=self.camera.device)
        self.camera.set_world_poses_from_view(eyes,targets)
    def capture(self,timestamp):
        import isaaclab.sim as sim_utils
        from env_dataset import WristCamera
        actual=list(self.camera._view.prim_paths)
        rendered=[str(p.GetPath()) for p in sim_utils.find_matching_prims(self.camera.cfg.prim_path)]
        if actual!=rendered:raise RuntimeError('Overview renderer order differs from camera pose order')
        elapsed=0. if self.timestamp is None else timestamp-self.timestamp
        if elapsed<0:raise ValueError('Overview video clock moved backwards')
        self.camera.update(elapsed,force_recompute=True);self.timestamp=timestamp
        rgb=WristCamera.numpy(self.camera.data.output['rgb'])[...,:3].astype(np.uint8)
        return rgb[self.indices]

class RolloutVideoRecorder:
    def __init__(self,directory,grid_ids,chunk,fps=30,algorithm="DP",record_grid_ids=None):
        import imageio.v2 as imageio
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.algorithm=algorithm;self.chunk=chunk;self.grid_ids=list(grid_ids);self.fps=fps;self.counts=[0]*len(grid_ids);self.writers=[]
        if len(set(self.grid_ids))!=len(self.grid_ids):raise ValueError('Video grid IDs must be unique')
        self.selected=set(grid_ids if record_grid_ids is None else record_grid_ids)
        if not self.selected<=set(grid_ids):raise ValueError('Unknown recording grid')
        self.paths=[self.directory/f'{g}_overview_wrist.mp4' for g in grid_ids]
        if any(p.exists() for p in self.paths):raise FileExistsError('Choose fresh video filenames')
        for grid,path in zip(self.grid_ids,self.paths):
            if grid not in self.selected:
                self.writers.append(None);continue
            self.writers.append(imageio.get_writer(str(path),fps=fps,codec='libx264',macro_block_size=1,
                ffmpeg_params=['-preset','veryfast','-crf','21','-threads','1'],pixelformat='yuv420p'))
    def append(self,overview,wrist,times,openings,done):
        for i,writer in enumerate(self.writers):
            if writer is None:continue
            frame=compose_frame(overview[i],wrist[i],self.grid_ids[i],float(times[i]),float(openings[i]),self.chunk,bool(done[i]),algorithm=self.algorithm)
            writer.append_data(frame);self.counts[i]+=1
            if done[i]:writer.close();self.writers[i]=None
    def close(self):
        for i,writer in enumerate(self.writers):
            if writer is not None:writer.close();self.writers[i]=None
    def metadata(self):
        return [dict(grid_id=g,file=str(p.resolve()),frames=n,fps=self.fps,layout='overview_left_wrist_RGB_right',playback='simulation_time') for g,p,n in zip(self.grid_ids,self.paths,self.counts) if g in self.selected]
