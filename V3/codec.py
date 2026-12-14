"""Use the pinned Wan 2.1 codec shipped with FlashRender, always in eval mode."""
import torch
from .common import asset
from .vendor.wan_video_vae import WanVideoVAE

def state(name):
    p=asset(name)
    return torch.load(p,map_location='cpu',weights_only=True,mmap=True)

def codec():
    model=WanVideoVAE()
    params=model.state_dict_converter().from_civitai(state('Wan2.1_VAE.pth'))
    model.load_state_dict(params,strict=True,assign=True)
    return model.cuda().bfloat16().eval().requires_grad_(False)

def encode(model,frames):
    assert frames.shape==(9,3,256,448)
    inp=frames.permute(1,0,2,3)[None].contiguous().bfloat16()
    z=model.single_encode(inp,'cuda')
    assert z.shape==(1,16,3,32,56) and torch.isfinite(z).all()
    return z

def decode(model,z):
    clip=model.single_decode(z.contiguous().bfloat16(),'cuda')
    assert clip.shape==(1,3,9,256,448) and torch.isfinite(clip).all()
    return ((clip[0].permute(1,2,3,0).float()+1)*127.5).round().byte().contiguous().cpu().numpy()
