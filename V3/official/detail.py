"""Keep the original UVE colour and geometry. Let the source supply local detail
where the visual correction and clean video agree. No sharpening or RGB postprocess.
"""
import torch
from V3.memory.gate import mag,mean3
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    measured=(1-masks(regions['void'])).square()
    if area is not None:measured=measured*(1-area.clamp(0.,1.)).square()
    x,g,source=flatten(z),flatten(orig),flatten(clean)
    # In the encoder's native feature units, estimate whether the source is more
    # structured than the generated clip. Ignore low-amplitude disagreement.
    dx=x-mean3(x)
    dg=g-mean3(g)
    ds=source-mean3(source)
    margin=((mag(ds)-mag(dg))/(mag(ds)+mag(dg)+.02)).clamp_min(0.)
    agree=(1.-mag(ds-dx)/(mag(ds)+mag(dx)+.02)).clamp(0.,1.)
    trust=measured*agree*margin
    w=torch.lerp(a,a.clamp_min(.97),trust)
    # Blend two existing residuals, never amplify the high band beyond both.
    reference=x+trust*(ds-dx)
    info.update(detail=dict(mean=float(trust.mean()),maximum=float(trust.max())))
    return torch.lerp(g,reference,w),w
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
