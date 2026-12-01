"""Fixed Train-window diagnostics in physical units; no effect on optimizer RNG."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from policies.models import seeded_rng
from policies.inference import prepare_batch
from pose_repr import pose10_to_8

@torch.no_grad()
def motion_probe(model,loader,normalizer,device):
    previous=model.training;model.eval();losses=[];xyz=[];gripper=[];rotations=[];invalid_rotation_batches=0
    try:
        for number,batch in enumerate(loader):
            b=prepare_batch(batch,device,[180,320]);generator=torch.Generator(device=device).manual_seed(123+number)
            prediction=model.predict(b['observations'],generator=generator)
            target=b['actions'][:,1:1+prediction.shape[1]];valid=b['action_valid'][:,1:1+prediction.shape[1]]
            error=(prediction-target).abs()*valid.unsqueeze(-1)
            losses.extend((error.sum((1,2))/(valid.sum(1)*10).clamp_min(1)).cpu().tolist())
            use=valid[:,:8].cpu().numpy();p=normalizer.inverse(prediction[:,:8].cpu().numpy(),'action')[use];t=normalizer.inverse(target[:,:8].cpu().numpy(),'action')[use]
            xyz.extend((np.linalg.norm(p[:,:3]-t[:,:3],axis=1)*1000).tolist());gripper.extend((np.abs(p[:,9]-t[:,9])*1000).tolist())
            try:
                pq=pose10_to_8(p)[:,3:7];tq=pose10_to_8(t)[:,3:7];rotations.extend(((Rotation.from_quat(pq).inv()*Rotation.from_quat(tq)).magnitude()*180/np.pi).tolist())
            except ValueError:invalid_rotation_batches+=1
    finally:model.train(previous)
    def stats(a):return {'mean':float(np.mean(a)),'p95':float(np.percentile(a,95))} if a else None
    return dict(scope='fixed80 Train windows;normalized L1 over15 predicted actions;physical errors over first8 executed actions,valid padding mask',normalized_action_l1=float(np.mean(losses)),xyz_mm=stats(xyz),rotation_deg=stats(rotations),gripper_mm=stats(gripper),invalid_rotation_batches=invalid_rotation_batches)
