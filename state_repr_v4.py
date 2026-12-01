"""Explicit oracle learning state; BASE metres, row-wise rotation6D, no future samples."""
import numpy as np
from pose_repr import pose8_to_10
STATE_REPRESENTATION='tcp_hole_peg_truth_v4'
NORMALIZATION_SCHEMA='yam_state22_action10_normalization_v4'
TCP_LOW=[0.,-.25,0.,-1.,-1.,-1.,-1.,-1.,-1.,0.]
TCP_HIGH=[.5,.30,.30,1.,1.,1.,1.,1.,1.,.093961]
STATE_LOW=TCP_LOW+[0.,-.25,0.]+[0.,-.25,0.]+[-1.]*6
STATE_HIGH=TCP_HIGH+[.5,.30,.30]+[.5,.30,.30]+[1.]*6
STATE_FIELDS=['tcp_x_m','tcp_y_m','tcp_z_m']+[f'tcp_rot6d_{i}' for i in range(6)]+['gripper_opening_m','hole_mouth_x_m','hole_mouth_y_m','hole_mouth_z_m','peg_x_m','peg_y_m','peg_z_m']+[f'peg_rot6d_{i}' for i in range(6)]
def encode_state22(tcp_pose8,hole_mouth_xyz,peg_pose7):
    tcp=np.asarray(tcp_pose8);hole=np.asarray(hole_mouth_xyz);peg=np.asarray(peg_pose7)
    if tcp.shape[-1]!=8 or hole.shape!=tcp.shape[:-1]+(3,) or peg.shape!=tcp.shape[:-1]+(7,):raise ValueError('Require matching TCP8/hole3/peg7 shapes')
    if not np.isfinite(hole).all():raise ValueError('Nonfinite hole position')
    peg8=np.concatenate([peg,np.zeros(peg.shape[:-1]+(1,))],axis=-1)
    return np.concatenate([pose8_to_10(tcp),hole,pose8_to_10(peg8)[...,:9]],axis=-1).astype(np.float32)
