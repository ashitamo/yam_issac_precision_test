"""BASE absolute pose with UMI row-wise rotation6D; no relative-frame change."""
import numpy as np
from scipy.spatial.transform import Rotation

def pose8_to_10(value):
    x=np.asarray(value)
    if x.shape[-1]!=8 or not np.isfinite(x).all():raise ValueError('Expected finite absolute pose8')
    norm=np.linalg.norm(x[...,3:7],axis=-1,keepdims=True)
    if np.any(norm<1e-8):raise ValueError('Zero quaternion')
    shape=x.shape[:-1]
    matrix=Rotation.from_quat((x[...,3:7]/norm).reshape(-1,4)).as_matrix().reshape(*shape,3,3)
    return np.concatenate([x[...,:3],matrix[...,:2,:].reshape(*shape,6),x[...,7:8]],axis=-1).astype(np.float32)

def pose10_to_8(value):
    x=np.asarray(value)
    if x.shape[-1]!=10 or not np.isfinite(x).all():raise ValueError('Expected finite pose10')
    first=x[...,3:6];second=x[...,6:9]
    n1=np.linalg.norm(first,axis=-1,keepdims=True)
    if np.any(n1<1e-8):raise ValueError('Degenerate rotation6D first vector')
    b1=first/n1;orth=second-np.sum(second*b1,axis=-1,keepdims=True)*b1
    n2=np.linalg.norm(orth,axis=-1,keepdims=True)
    if np.any(n2<1e-8):raise ValueError('Collinear rotation6D vectors')
    b2=orth/n2;matrix=np.stack([b1,b2,np.cross(b1,b2)],axis=-2)
    shape=x.shape[:-1];q=Rotation.from_matrix(matrix.reshape(-1,3,3)).as_quat().reshape(*shape,4)
    return np.concatenate([x[...,:3],q,x[...,9:10]],axis=-1).astype(np.float32)
