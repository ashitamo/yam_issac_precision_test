"""Checkpoint inference and explicit normalized-output -> absolute TCP boundary."""
import numpy as np
import torch
from torch.nn import functional as F
from dataset_v2 import Normalizer
from .models import build_policy


def decode_absolute_actions(prediction,normalizer,max_opening):
    if isinstance(prediction,torch.Tensor):prediction=prediction.detach().cpu().numpy()
    requested=normalizer.inverse(prediction,'action')
    if requested.shape[-1]==10:
        from pose_repr import pose10_to_8
        requested=pose10_to_8(requested)
    if requested.shape[-1]!=8 or not np.isfinite(requested).all():
        raise ValueError('Policy output is not finite absolute TCP V2')
    accepted=requested.copy()
    norm=np.linalg.norm(accepted[...,3:7],axis=-1,keepdims=True)
    if np.any(norm<1e-8):raise ValueError('Cannot normalize a zero predicted quaternion')
    q=accepted[...,3:7]/norm
    pivot=np.take_along_axis(q,np.argmax(np.abs(q),axis=-1)[...,None],axis=-1)
    accepted[...,3:7]=q*np.where(pivot<0,-1.,1.)
    accepted[...,:3]=np.clip(accepted[...,:3],-2.,2.)
    accepted[...,7]=np.clip(accepted[...,7],0.,max_opening)
    return requested,accepted.astype(np.float32)


def prepare_batch(batch,device,image_size):
    out={key:value.to(device) for key,value in batch.items() if isinstance(value,torch.Tensor)}
    rgb=batch['observations']['rgb'].to(device)
    b,o,c,h,w=rgb.shape
    if [h,w]!=list(image_size):
        rgb=F.interpolate(rgb.reshape(b*o,c,h,w),size=image_size,mode='bilinear',align_corners=False).reshape(b,o,c,*image_size)
    out['observations']=dict(rgb=rgb,state=batch['observations']['state'].to(device))
    return out


@torch.no_grad()
def action_prediction_loss(model,batch,seed=0,max_samples=None):
    """Inference-action normalized L1, masked and aligned; not an optimizer objective."""
    size=len(batch['actions']) if max_samples is None else min(max_samples,len(batch['actions']))
    observations={k:v[:size] for k,v in batch['observations'].items()}
    device=batch['actions'].device
    generator=torch.Generator(device=device).manual_seed(seed)
    previous=model.training
    try:
        model.eval()
        prediction=model.predict(observations,generator=generator)
    finally:model.train(previous)
    config=getattr(model,'config',{})
    offset=config.get('observation_horizon',1)-1 if config.get('action_alignment')=='official_dp' else 0
    target=batch['actions'][:size,offset:offset+prediction.shape[1]]
    valid=batch['action_valid'][:size,offset:offset+prediction.shape[1]]
    if target.shape!=prediction.shape or not valid.any():raise ValueError('Invalid action diagnostic alignment')
    # Average dimensions/timesteps within each window, then average windows.
    error=(prediction.float()-target.float()).abs()*valid.unsqueeze(-1)
    return (error.sum((1,2))/(valid.sum(1)*prediction.shape[-1]).clamp_min(1)).mean()


class PolicyInference:
    def __init__(self,checkpoint,device='cpu',seed=0):
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state.get('schema')!='yam_policy_checkpoint_v1':raise ValueError('Unsupported policy checkpoint')
        self.config=state['config'];self.device=torch.device(device)
        config=dict(self.config['model'],backbone_weights='none')
        self.model=build_policy(config).to(self.device)
        self.model.load_state_dict(state['ema'] if state.get('ema') is not None else state['model'])
        self.model.to(self.device).eval()
        normalizer_class=Normalizer
        if state['normalization'].get('schema')=='yam_pose10_normalization_v3':
            from dataset_pose_v3 import PoseNormalizer
            normalizer_class=PoseNormalizer
        elif state['normalization'].get('schema')=='yam_state22_action10_normalization_v4':
            from dataset_state_v4 import StateNormalizer
            normalizer_class=StateNormalizer
        self.normalizer=normalizer_class(state['normalization'],self.config['training']['normalization'])
        self.generator=torch.Generator(device=self.device).manual_seed(seed)
        self.checkpoint=state
        robot=state['collection_metadata']['robot_config']
        self.max_opening=-2*robot['gripper_joint_open_m']-robot['gripper_contact_overlap_m']

    @torch.no_grad()
    def predict(self,observations,observation_valid=None,max_opening=None,allow_invalid=False):
        batch=dict(observations=observations)
        if observation_valid is not None:batch['observation_valid']=observation_valid
        prepared=prepare_batch(batch,self.device,self.config['training']['image_size'])
        # Inputs are raw SI here; training Dataset applies the same affine map.
        state=prepared['observations']['state'].cpu().numpy()
        prepared['observations']['state']=torch.from_numpy(self.normalizer.transform(state,'state')).to(self.device)
        predicted=self.model.predict(prepared['observations'],generator=self.generator,
                                     observation_valid=prepared.get('observation_valid'))
        self.last_requested_model_action=self.normalizer.inverse(predicted.detach().cpu().numpy(),'action')
        opening=self.max_opening if max_opening is None else max_opening
        if not allow_invalid:return decode_absolute_actions(predicted,self.normalizer,opening)
        requested=[];accepted=[]
        for row in predicted:
            try:r,a=decode_absolute_actions(row,self.normalizer,opening)
            except ValueError:r=a=np.full((row.shape[0],8),np.nan,dtype=np.float32)
            requested.append(r);accepted.append(a)
        return np.stack(requested),np.stack(accepted)
