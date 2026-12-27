"""Spatially restricted velocity guidance, on two future latent slots only."""
import torch
from torch import nn
from torch.nn import functional as F

LIMITS=(.18,.95)
def grouped(mask):
    # Two non-overlapping temporal groups, four frames of 8x8 pixels per slot.
    return F.avg_pool2d(mask[:,None].float(),8).reshape(2,4,1,32,56).mean(1)

def mag(x):
    return x.abs().mean(1,keepdim=True)

def average(x):
    return F.avg_pool2d(x,3,1,1,count_include_pad=False)

class RegionControl(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual=nn.Conv2d(384,12,1,bias=False)
        self.geom=nn.Conv2d(52,12,1)
        self.norm=nn.GroupNorm(3,12)
        self.local=nn.Sequential(nn.Conv2d(12+12,24,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(24,12,1),nn.SiLU())
        self.heads=nn.ModuleList([nn.Conv2d(12,1,1) for _ in range(2)])
        for head in self.heads:
            nn.init.normal_(head.weight,std=.01)
            nn.init.zeros_(head.bias)

    def condition(self,visual,geo,masks):
        assert visual.shape==(2,384,16,28) and geo.shape==(2,52,16,28)
        out=grouped(masks['outside'])
        miss=grouped(masks['void'])
        retrieved=grouped(masks['retrieved'])
        conditions=self.norm(self.visual(visual.float())+self.geom(geo.float()))
        aligned=F.interpolate(conditions,scale_factor=2,mode='bilinear',align_corners=False)
        four=geo.reshape(2,4,13,16,28)
        visible,confidence=[F.interpolate(four[:,:,j].mean(1,keepdim=True),scale_factor=2) for j in (1,0)]
        return aligned,out,miss,retrieved,visible,confidence

    def forward(self,source,x,velocity,sigma,stage,condition):
        """v = (noisy - estimated clean)/sigma. Pull only supported conflicts toward the draft."""
        if stage not in (0,1) or not 0<sigma<=1:raise ValueError('bad noise stage')
        ctx,out,miss,retrieved,visible,confidence=condition
        src=source[0,:,1:].transpose(0,1).float()
        y=x[0,:,1:].transpose(0,1).float()
        v=velocity[0,:,1:].transpose(0,1).float()
        est=y-sigma*v
        a=mag(src-average(src))
        b=mag(est-average(est))
        diff=mag(src-est)
        contrast=(a-b)/(a+b+.02)
        # No updates for a whole missing block or agreement between the two sources.
        support=(1-miss).square()
        disagreement=((diff-.045)/.22).clamp(0,1)
        # Outside the central crop the same camera can still provide wide pixels.
        # Require stronger disagreement on reliable interior content.
        edge=(1-visible+out+retrieved).clamp(0,1)
        conflict=torch.maximum(edge, ((contrast-.08)/.45).clamp(0,1))
        permitted=support*disagreement*conflict
        info=torch.cat([a,b,diff,average(diff),contrast,visible,confidence,out,miss,retrieved,
                        torch.full_like(a,sigma),torch.full_like(a,float(stage))],1)
        features=self.local(torch.cat([ctx,info],1))
        gate=LIMITS[stage]*permitted*torch.sigmoid(self.heads[stage](features))
        # Smooth bound on the velocity deviation. No raw RGB composition.
        delta=2.*torch.tanh(gate*(est-src)/(2.*sigma))
        return delta,gate,permitted>0

def advance(net,ctx,z,x,v,schedule,i):
    """Integrate v + delta, retaining the scheduler's original BF16 rounding on untouched cells."""
    end=len(schedule.timesteps)-1
    if i not in (end-1,end):raise ValueError('invalid step')
    sigma=float(schedule.sigmas[i])
    dt=(float(schedule.sigmas[i+1]) if i<end else 0.)-sigma
    delta,gate,allow=net(z,x,v,sigma,1+i-end,ctx)
    baseline=schedule.step(v,schedule.timesteps[i],x)
    future=(baseline[0,:,1:].transpose(0,1).float()+dt*delta).to(baseline.dtype)
    result=torch.cat([baseline[:,:,:1],future.transpose(0,1)[None]],2)
    return result,(delta,gate,allow)

def stats(row):
    delta,gate,allow=(t.detach() for t in row)
    assert torch.isfinite(delta).all() and not (delta*(~allow)).any()
    return dict(gate_mean=float(gate.mean()),rms=float(delta.square().mean().sqrt()),maximum=float(delta.abs().max()),
                changed=int(torch.count_nonzero(delta)),allowed=int(allow.sum()))
