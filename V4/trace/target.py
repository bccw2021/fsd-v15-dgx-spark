"""Control the target at the last integration step. All inputs are causal."""
import torch
from V3.memory import gate
from .guidance import footprint

def geometry(d):
    # Static support addresses the background. Tracked appearances take precedence.
    pose=d['pose']
    z=d['z']
    theta=torch.rad2deg(torch.atan2(pose[4::4,0,2],pose[4::4,2,2])).to(device=z.device,dtype=torch.float32)
    large=bool(theta[-1].abs()>gate.LIMIT)
    obj=footprint(d['area'])
    miss=gate.masks(d['void'])
    src=gate.flatten(z)
    gen=gate.flatten(d['pred'])
    residual=d['residual'][0].transpose(0,1).float()
    vis=d['visibility'][0].transpose(0,1).float()
    return src,gen,residual,vis,theta,large,miss,obj

def integrate(net,d,mode):
    src,gen,delta,vis,theta,large,miss,obj=geometry(d)
    if mode not in ('project','balance','detail'):
        from .refine import refine
        return refine(net,d,mode)
    # Only convert at the end. The target correction cannot alter the video
    # passed to the frozen renderer. No transfer to the current latent.
    projected=src+delta*(vis*(1-obj) if large else 1.)
    weight=net(gate.features(projected,gen,miss,theta))
    if large:
        if d['arrivals']:
            weight=torch.lerp(weight,torch.full_like(weight,.97),.65*(1-obj).square()*(1-miss).square())
        weight=torch.lerp(weight,torch.full_like(weight,.97),obj)
        if mode=='project':
            out=torch.lerp(gen,projected,weight)
        else:
            strength=.85 if mode=='balance' else .6
            out=torch.lerp(gen,src,weight)+strength*delta*vis*(1-obj)
    else:
        if mode=='project':
            out=torch.lerp(gen,projected,.8+.2*weight)
        elif mode=='balance':
            out=torch.lerp(gen,src,.65+.35*weight)+.90*delta
        else:
            out=torch.lerp(gen,src,.5+.5*weight)+.65*delta
    pred=d['pred']
    result=torch.cat((pred[:,:,:1],out.transpose(0,1)[None].to(pred)),2)
    return result,weight,obj
