"""Single-camera causal FlashRender inference. No reference images enter this module."""
from __future__ import annotations

import numpy as np
import torch
from einops import rearrange
from safetensors.torch import load_file
from tokenizers import Tokenizer

from . import bridge
from .codec import codec, decode, state
from .common import V, ROOT, RUN, asset, check_vendor, digest, read, sha, stamp
from .kernel import adjust_to_FlashRender, model_fn_wan_video
from .vendor.flow_match import FlowMatchScheduler
from .vendor.utils import init_weights_on_device
from .vendor.wan_video_camera_controller import SimpleAdapter
from .vendor.wan_video_dit import WanModel, FLASH_ATTN_2_AVAILABLE
from .vendor.wan_video_image_encoder import WanImageEncoder
from .vendor.wan_video_text_encoder import WanTextEncoder

PROMPT = 'a front facing dashcam view of a road'
WEIGHTS = 'onpolicy_epoch_5.safetensors'
ADAPTER = RUN/'causal/adapter.pt'
SHAPE = (1, 16, 3, 32, 56)


def load_projection():
    summary = read(ADAPTER.with_name('summary.json'))
    if sha(ADAPTER) != summary['weight_sha256']:
        raise ValueError('changed projection')
    fit = torch.load(ADAPTER, map_location='cpu', weights_only=True)
    cfg = fit['config']
    if cfg['contract'] != 'V3-UVE-Wan21-417x16-causal' or cfg['commit'] != check_vendor():
        raise ValueError('wrong projection')
    for p, h in cfg['files'].items():
        if sha(ROOT/p) != h:
            raise ValueError('changed training dependency '+p)
    weight = fit['weight']
    if weight.shape != (417,16) or not torch.isfinite(weight).all():
        raise ValueError('invalid projection')
    return weight.cuda(), summary['weight_sha256']


def frozen(model):
    return model.requires_grad_(False).eval().to(device='cuda', dtype=torch.bfloat16)


def make_dit():
    base = load_file(str(asset('diffusion_pytorch_model.safetensors')))
    params, cfg = WanModel.state_dict_converter().from_civitai(base)
    if (cfg['in_dim'], cfg['dim'], cfg['num_layers'], cfg['in_dim_control_adapter']) != (32,1536,30,24):
        raise ValueError('unexpected Wan2.1 camera backbone')
    with init_weights_on_device():
        m = WanModel(**cfg)
    m.load_state_dict(params, strict=True, assign=True)
    return m, cfg


def make_flash():
    policy = read(asset('config.json', repo='byeongjun-park/FlashRender'))
    if policy['checkpoints'][WEIGHTS]['inference_mode']!='any' or policy['checkpoints'][WEIGHTS]['num_inference_steps']!=4:
        raise ValueError('wrong stage')
    dit, cfg = make_dit()
    before = set(dit.state_dict())
    # First load the entire Wan camera network. Then replace its trained subset.
    dit = adjust_to_FlashRender(dit, None, training=False)
    extra = set(dit.state_dict()) - before
    raw = load_file(str(asset(WEIGHTS)))
    overlay = {k:v for k,v in raw.items() if not k.startswith('alignment_loss.')}
    if not extra or not extra.issubset(overlay):
        raise ValueError(f'untrained FlashRender parameters {sorted(extra-set(overlay))}')
    missing, unexpected = dit.load_state_dict(overlay, strict=False, assign=True)
    if unexpected or set(missing) != before - set(overlay):
        raise ValueError(f'incompatible overlay {unexpected}')
    identity = dict(config=cfg, backbone_tensors=len(before), overlay_tensors=len(overlay),
                    added_tensors=len(extra), kept_base_tensors=len(missing),
                    skipped_training_tensors=len(raw)-len(overlay), checkpoint=WEIGHTS,
                    attention='flash_attn' if FLASH_ATTN_2_AVAILABLE else 'torch.sdpa',
                    parameters=sum(p.numel() for p in dit.parameters()))
    return frozen(dit), identity


def make_image():
    with init_weights_on_device():
        net = WanImageEncoder()
    weights = state('models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth')
    net.load_state_dict(net.state_dict_converter().from_civitai(weights), strict=True, assign=True)
    return frozen(net)


def prompt_tokens():
    tokenizer = Tokenizer.from_file(str(asset('google/umt5-xxl/tokenizer.json')))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(length=512, pad_id=0, pad_token='<pad>')
    seq = tokenizer.encode(PROMPT)
    length = sum(seq.attention_mask)
    if not 1 < length < 512 or seq.ids[length-1]!=1:
        raise ValueError('expected uMT5 end-of-sequence')
    return torch.tensor([seq.ids]), torch.tensor([seq.attention_mask]), length


@torch.no_grad()
def text_context():
    ids, mask, length = prompt_tokens()
    with torch.device('meta'):
        net = WanTextEncoder()
    net.load_state_dict(state('models_t5_umt5-xxl-enc-bf16.pth'),strict=True,assign=True)
    context = frozen(net)(ids.cuda(),mask.cuda())
    context[:,length:] = 0
    assert context.shape == (1,512,4096) and torch.isfinite(context).all()
    return context


def pack_camera(k, pose, device):
    # Pixel coordinates in K start at 0. Upstream rays start at the half pixel.
    fx, fy = k[0,0]/448, k[1,1]/256
    cx, cy = (k[0,2]+.5)/448, (k[1,2]+.5)/256
    params = torch.tensor([0.,fx,fy,cx,cy,0.,0.],device=device,dtype=torch.float32)
    extr = pose[:,:3,:].reshape(9,12).to(device)
    return torch.cat([params.expand(9,-1),extr],dim=1)[None]


def camera_inputs(k, source, target, device='cuda'):
    source, target = bridge.poses(source), bridge.poses(target)
    if k.shape != (3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1]) <= 0:
        raise ValueError('invalid intrinsics')
    def rays(p):
        raw = SimpleAdapter.process_camera_coordinates(256,448,pack_camera(k,p,device))
        pad = torch.cat([raw[:,:1].expand(-1,4,-1,-1,-1),raw[:,1:]],1)
        return rearrange(pad,'b (f k) h w c -> b (c k) f h w',k=4).contiguous().bfloat16()
    rel = (torch.linalg.inv(source.double())@target.double())[:,:3,:].reshape(1,9,12)
    rel = torch.cat([rel[:,:1].expand(-1,4,-1),rel[:,1:]],1)
    return dict(cond_plucker_embedding=rays(source), control_camera_latents_input=rays(target),
                rel_pose_embedding=rearrange(rel,'b (f k) c -> b f (c k)',k=4).to(device,torch.bfloat16))


def scheduler():
    s = FlowMatchScheduler(shift=5, sigma_min=0., extra_one_step=True)
    s.set_timesteps(4,shift=5)
    return s


def denoise(model, x, context, clip, z, controls):
    s = scheduler()
    if x.shape != SHAPE or z.shape != SHAPE or clip.shape!=(1,257,1280):
        raise ValueError('invalid FlashRender conditions')
    for i,t in enumerate(s.timesteps):
        a = t[None].to(x.device)
        b = s.timesteps[i+1][None].to(x.device) if i+1<len(s.timesteps) else torch.zeros_like(a)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            velocity, _ = model_fn_wan_video(dit=model, latents=x, timestep=a, timestep_r=b,
                                            context=context, clip_feature=clip, y=z, **controls)
        x = s.step(velocity,t,x)
    return x


class Renderer:
    @torch.no_grad()
    def __init__(self):
        self.weight, proj_hash = load_projection()
        print('encoding fixed caption',flush=True)
        self.context = text_context()
        torch.cuda.empty_cache()
        print('loading CLIP and Wan 2.1 codec',flush=True)
        self.image, self.vae = make_image(), codec()
        print('loading camera backbone + FlashRender',flush=True)
        self.dit, identity = make_flash()
        self.identity = dict(**identity, upstream=check_vendor(), projection_sha256=proj_hash,
                             prompt=PROMPT, prompt_sha256=digest(self.context), mode='any',
                             timesteps=scheduler().timesteps.tolist(), latent_shape=list(SHAPE),
                             dtype='bfloat16', fps=10, weights=read(V/'weights.json'))

    @torch.no_grad()
    def render(self, shot, seed=17, variant='main'):
        if variant not in ('main','without_feature','reverse_yaw','geometry_only'):
            raise ValueError(variant)
        t0 = stamp()
        z, src, info = bridge.condition(self.vae,shot,self.weight,disable_visual=variant=='without_feature')
        if variant=='geometry_only':
            z, *_ = bridge.source(self.vae,shot.wide_rgb,shot.depth_m,shot.K,src)
            assert digest(z)==info['source_initial_sha']
        t1 = stamp()
        target = shot.poses_m.copy()
        if variant=='reverse_yaw':
            target[:,:3,:3] = target[:,:3,:3].transpose(0,2,1).copy()
        controls = camera_inputs(shot.K,src,target)
        first = torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1
        clip = self.image.encode_image([first])
        noise = torch.randn(SHAPE,generator=torch.Generator(device='cpu').manual_seed(seed)).to('cuda',torch.bfloat16)
        t2 = stamp()
        out = denoise(self.dit,noise,self.context,clip,z,controls)
        t3 = stamp()
        # RGB for *all* nine frames comes from the generated latent. No substitution or overlay.
        rgb = decode(self.vae,out)
        t4 = stamp()
        trace = dict(variant=variant, shared=info, source_sha256=digest(z), noise_sha256=digest(noise),
                     clip_sha256=digest(clip), latent_sha256=digest(out),
                     camera_hashes={k:digest(v) for k,v in controls.items()},
                     source_c2w_m=src.tolist(), target_c2w_m=target.tolist())
        seconds = dict(source=t1-t0, camera_clip_noise=t2-t1, flashrender=t3-t2, wan_decode=t4-t3)
        return rgb, trace, seconds
