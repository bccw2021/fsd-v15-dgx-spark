"""Vehicle-only intervention at three relative depths in FlashRender.

V3.kernel concatenates the target then the source at the very same camera
pose. Keep source, context and the cutoff plane intact. No inter-window state.
"""
from contextlib import contextmanager
import torch
import torch.nn.functional as F


def weights(area):
    if area.shape!=(2,1,32,56) or not torch.isfinite(area).all():
        raise ValueError('invalid vehicle confidence')
    # Two future planes, one prefix. Each patch contains 2 by 2 latent cells.
    pooled=F.avg_pool2d(area.clamp(0,1),2)
    return torch.cat([torch.zeros_like(pooled[:1]),pooled]).flatten().reshape(1,-1,1)


def transfer(x,w):
    if x.ndim!=3 or x.shape[1]!=2*w.shape[1]:
        raise ValueError('expected matching target/source patch grids')
    tgt,src=x.chunk(2,dim=1)
    # Preserve the scale of target activations. Bound each step in RMS.
    r=tgt.float().square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
    s=src.float().square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
    shift=src.float()*(r/s)-tgt.float()
    scale=shift.square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
    delta=w*.10*torch.minimum(r/scale,torch.ones_like(r))*shift
    enhanced=(tgt.float()+delta).to(tgt)
    diff=(enhanced.float()-tgt.float()).square().mean(-1)
    stats=torch.stack([(diff>0).sum(),diff.sum(),(diff.sqrt()/r.squeeze(-1)).max()])
    return torch.cat((enhanced,src),1),stats


@contextmanager
def conditioned(dit,area,trace):
    if len(dit.blocks)!=30:raise ValueError('wrong FlashRender revision')
    w=weights(area)
    frames=[]
    handles=[]
    ids=(9,19,29)
    def hook(_module,_args,x):
        out,changed=transfer(x,w)
        frames.append(changed)
        return out
    try:
        for i in ids:
            handles.append(dit.blocks[i].register_forward_hook(hook))
        yield
        assert len(frames)==4*len(ids)
        stats=torch.stack(frames).cpu().numpy()
        trace.update(blocks_one_based=[i+1 for i in ids],calls=len(frames),eligible=int((w>0).sum()),
                     changed=stats[:,0].astype('int64').tolist(),mse_sum=stats[:,1].tolist(),
                     max_relative_rms=float(stats[:,2].max()))
        assert trace['max_relative_rms']<=.11 and sum(trace['changed'])>0
    finally:
        for h in handles:h.remove()
