"""Window-level weights over intact demonstrations; no time compression or action editing."""
import numpy as np
from scipy.spatial.transform import Rotation

def pause_weights(actions,times,stages,future_steps=15,floor=.25):
    if not 0<floor<=1:raise ValueError('Invalid weight floor')
    a=np.asarray(actions);t=np.asarray(times);stages=np.asarray(stages)
    if a.shape!=(len(t),8) or len(stages)!=len(t) or np.any(np.diff(t)<=0):raise ValueError('Invalid action chronology')
    dt=np.diff(t)
    quiet=(np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1)/dt<.0001)&((Rotation.from_quat(a[:-1,3:7]).inv()*Rotation.from_quat(a[1:,3:7])).magnitude()/dt<np.deg2rad(.02))&(np.abs(np.diff(a[:,7]))/dt<.0001)
    eligible=~np.isin(stages[:-1],['close','release'])
    weights=np.ones(len(a),dtype=np.float64)
    for i in range(len(a)):
        end=min(len(quiet),i+future_steps-1)
        if end>i and stages[i] not in ('close','release'):
            fraction=np.mean(quiet[i:end]&eligible[i:end]);weights[i]=1-(1-floor)*fraction
    return weights
