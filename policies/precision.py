"""FP32 output projections retaining upstream parameter names and checkpoints."""
import torch
from torch import nn
from torch.nn import functional as F

class FP32Linear(nn.Linear):
    def forward(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            return F.linear(x.float(),self.weight.float(),None if self.bias is None else self.bias.float())

class FP32Conv1d(nn.Conv1d):
    def forward(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            return self._conv_forward(x.float(),self.weight.float(),None if self.bias is None else self.bias.float())

def protect_output_head(head):
    if isinstance(head,nn.Linear):head.__class__=FP32Linear
    elif isinstance(head,nn.Conv1d):head.__class__=FP32Conv1d
    else:raise TypeError('Unsupported output projection')
