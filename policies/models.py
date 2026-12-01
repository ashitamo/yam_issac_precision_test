"""Thin YAM adapters around Git checkouts; model algorithms live upstream."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from torch import nn
from torch.nn import functional as F
from .precision import protect_output_head

ROOT = Path(__file__).resolve().parents[1]
for path in (Path('/workspace/yam_policy_deps'), ROOT/'third_party/act',
             ROOT/'third_party/act/detr', ROOT/'third_party/diffusion_policy'):
    if not path.is_dir():
        raise RuntimeError(f'Missing policy checkout/dependencies: {path}; see docs/TRAINING_V1.md')
    sys.path.insert(0, str(path))


@contextmanager
def seeded_rng(generator, device):
    """Upstream uses global RNG; isolate validation/inference generator draws."""
    if generator is None:
        yield
        return
    devices = [device] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        seed = int(torch.randint(0, 2**31-1, (), device=device, generator=generator))
        # Only seed this device: collection may be using the other GPU.
        if device.type == 'cuda':
            with torch.cuda.device(device): torch.cuda.manual_seed(seed)
        else: torch.random.default_generator.manual_seed(seed)
        yield


class ACTPolicy(nn.Module):
    """Official DETRVAE, with latest observation and YAM dimension adaptation."""
    def __init__(self, config):
        super().__init__()
        from detr.models.detr_vae import build
        self.config = config
        if config.get('backbone', 'resnet18') != 'resnet18':
            raise ValueError('Official ACT adapter requires resnet18')
        self.use_history=config.get('act_use_observation_history',False)
        frames=config['observation_horizon'] if self.use_history else 1
        self.model = build(SimpleNamespace(
            state_dim=config.get('state_dim',7)*frames, action_dim=config.get('action_dim',8), num_queries=config['action_horizon'],
            camera_names=[f'rgb_t{i}' for i in range(frames)], temporal_camera_encoding=self.use_history, hidden_dim=config['hidden_dim'],
            nheads=config['heads'], enc_layers=config['layers'], dec_layers=config['layers'],
            dim_feedforward=4*config['hidden_dim'], dropout=config['dropout'], pre_norm=False,
            backbone='resnet18', lr_backbone=1e-5, masks=False, dilation=False,
            position_embedding='sine', pretrained_backbone=config.get('backbone_weights')=='imagenet'))
        if config.get('fp32_action_head',False):protect_output_head(self.model.action_head)
        self.register_buffer('rgb_mean', torch.tensor([.485,.456,.406]).view(1,1,3,1,1))
        self.register_buffer('rgb_std', torch.tensor([.229,.224,.225]).view(1,1,3,1,1))

    def inputs(self, observations):
        # Official ACT observes one current frame, not a fabricated history architecture.
        if self.use_history:
            return observations['state'].flatten(1), (observations['rgb']-self.rgb_mean)/self.rgb_std
        return observations['state'][:,-1], (observations['rgb'][:,-1:] - self.rgb_mean)/self.rgb_std

    def loss(self, batch, generator=None):
        state, image = self.inputs(batch['observations'])
        with seeded_rng(generator, state.device):
            pred, _, (mu, logvar) = self.model(state, image, None, batch['actions'], batch['is_pad'])
        valid = batch['action_valid'].unsqueeze(-1).expand_as(pred)
        l1 = (F.l1_loss(pred,batch['actions'],reduction='none')*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)
        l1 = l1.mean()
        mu,logvar=mu.float(),logvar.float()
        kl = (-.5*(1+logvar-mu.square()-logvar.exp()).sum(1)).mean()
        return dict(loss=l1+self.config['kl_weight']*kl,l1=l1,kl=kl)

    @torch.no_grad()
    def predict(self, observations, generator=None, observation_valid=None):
        state,image = self.inputs(observations)
        with seeded_rng(generator,state.device):
            return self.model(state,image,None)[0]


class DiffusionPolicy(nn.Module):
    """Official image policy/UNet/encoder/scheduler, normalized by common loader."""
    def __init__(self, config):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler
        from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
        from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer
        from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
        self.config=config
        if config.get('backbone','resnet18')!='resnet18':
            raise ValueError('Official DP adapter requires resnet18')
        shape=config.get('image_size',[360,640])
        meta={'action':{'shape':[config.get('action_dim',8)]}, 'obs':{'rgb':{'shape':[3,*shape],'type':'rgb'}, 'state':{'shape':[config.get('state_dim',7)],'type':'low_dim'}}}
        backbone=resnet18(weights=ResNet18_Weights.DEFAULT if config.get('backbone_weights')=='imagenet' else None)
        backbone.fc=nn.Identity()
        encoder=MultiImageObsEncoder(meta,backbone,use_group_norm=True,imagenet_norm=True)
        scheduler=DDIMScheduler(num_train_timesteps=config['diffusion_steps'], beta_schedule='squaredcos_cap_v2',
            clip_sample=config.get('clip_sample',True),prediction_type='epsilon')
        self.model=DiffusionUnetImagePolicy(meta,scheduler,encoder,horizon=config['action_horizon'],
            n_action_steps=config['action_horizon'],n_obs_steps=config['observation_horizon'],
            num_inference_steps=config['inference_steps'],down_dims=tuple(config['channels']),
            diffusion_step_embed_dim=config['hidden_dim'])
        if config.get('fp32_action_head',False):protect_output_head(self.model.model.final_conv[-1])
        # Data and actions already normalized using Train-only statistics; avoid double normalization.
        for key in ('rgb','state','action'):
            self.model.normalizer[key]=SingleFieldLinearNormalizer.create_identity()
        self.model.normalizer.requires_grad_(False)

    def loss(self,batch,generator=None):
        # Canonicalize padding before the upstream temporal convolution sees it.
        actions=batch['actions'].clone()
        valid=batch['action_valid']
        positions=torch.arange(valid.shape[1],device=valid.device)
        last=torch.where(valid,positions,-1).max(1).values
        if (last<0).any(): raise ValueError('Empty action window')
        tail=actions[torch.arange(len(actions),device=actions.device),last]
        actions=torch.where((positions[None,:]>last[:,None]).unsqueeze(-1),tail[:,None],actions)
        with seeded_rng(generator,actions.device):
            loss=self.model.compute_loss(dict(obs=batch['observations'],action=actions,valid_mask=valid))
        return dict(loss=loss,mse=loss)

    @torch.no_grad()
    def predict(self,observations,generator=None,observation_valid=None):
        with seeded_rng(generator,observations['state'].device):
            # Loader starts targets at t, so use complete action_pred (offset 0).
            predicted=self.model.predict_action(observations)['action_pred']
            offset=self.config['observation_horizon']-1 if self.config.get('action_alignment')=='official_dp' else 0
            return predicted[:,offset:]


def build_policy(config):
    if config['algorithm']=='act': return ACTPolicy(config)
    if config['algorithm']=='dp': return DiffusionPolicy(config)
    raise ValueError('Unknown policy algorithm')
