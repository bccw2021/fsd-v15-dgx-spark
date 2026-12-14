"""Small latent residual predictor. No training tensors enter the render process."""
import torch
from torch import nn
from torch.nn import functional as F
from V3.memory.gate import flatten,masks
from V3.common import ROOT,sha

class Fill(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(34,32,1),nn.SiLU(),
            nn.Conv2d(32,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(24,16,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,g,m):
        v=torch.linspace(-1,1,x.shape[-2],device=x.device).view(1,1,-1,1).expand_as(m)
        return .45*self.net(torch.cat([x,g,m,v],1)).tanh()

def restore():
    from .texture_id import CHECK
    p=ROOT/'runs/v3-occlusion-20261214/texture/adapter.pt'
    assert sha(p)==CHECK
    state=torch.load(p,weights_only=True,map_location='cpu')
    assert state['config']['source']==sha(__file__)
    net=Fill()
    net.load_state_dict(state['model'])
    return net.requires_grad_(False).eval().to('cuda')

def blend(net,z,orig,regions,pose,area,info,adapter,strength):
    from .layers import readout as prior
    out,a=prior(net,z,orig,regions,pose,area,info)
    if a is None:return out,a
    missing=masks(regions['void'])
    w=missing.clone()
    w[0]=0.
    if area is not None:w*=1-F.max_pool2d(area,3,stride=1,padding=1)
    shift=adapter(flatten(z),flatten(orig),missing)*w*strength
    y=flatten(out)+shift
    info['completion']=dict(scale=strength,active_cells=int((w>0).sum()),rms=float(shift.square().mean().sqrt()))
    return torch.cat((out[:,:,:1],y.transpose(0,1)[None].to(out)),2),a
