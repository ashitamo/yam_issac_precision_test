"""Training-only arithmetic modes; never configure physics from inference."""
from contextlib import nullcontext
import torch

def configure_precision(mode,device):
    if mode not in ('fp32','tf32','bf16'):raise ValueError('precision must be fp32, tf32 or bf16')
    device=torch.device(device)
    if mode!='fp32' and device.type!='cuda':raise ValueError('Accelerated training precision requires CUDA')
    if mode=='bf16':
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():raise ValueError('GPU does not support BF16')
    torch.backends.cuda.matmul.allow_tf32=mode=='tf32'
    torch.backends.cudnn.allow_tf32=mode=='tf32'

def autocast_training(mode,device):
    return torch.autocast(device_type='cuda',dtype=torch.bfloat16) if mode=='bf16' else nullcontext()
