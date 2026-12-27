"""Scoped Wan 2.1 replay options for the single, serialized V4 worker.

Decode exactly the same one-slot calls as VideoVAE_.decode. Transfer a completed
four-frame group to the CPU before decoding the next one. No cross-shot state.
"""
from contextlib import ExitStack, contextmanager
from functools import partial
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from V3 import codec
from V3.vendor import wan_video_vae as vae

MODES = ('base', 'split', 'fast', 'pad', 'layout')


def _norm(layer, x):
    # Keep reduction and rounding order. Pinned RMS_norm adds a scalar zero.
    y = F.normalize(x, dim=1 if layer.channel_first else -1)
    return y.mul_(layer.scale).mul_(layer.gamma)


def _double(x):
    # Wan's integer nearest-exact 2x resize simply repeats each element.
    n,c,h,w = x.shape
    return x.view(n,c,h,1,w,1).expand(n,c,h,2,w,2).reshape(n,c,h*2,w*2)


def _conv(layer, implicit, layout, x, cache_x=None):
    left,right,top,bottom,before,after = layer._padding
    if cache_x is not None and before:
        before -= cache_x.size(2)
        x = torch.cat((cache_x, x), dim=2)
    if implicit:
        spatial = (0, top, left)
        border = (0,0,0,0,before,after)
    else:
        spatial = (0,0,0)
        border = (left,right,top,bottom,before,after)
    if any(border):
        x = F.pad(x, border)
    if layout:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    return F.conv3d(x, layer.weight, layer.bias, layer.stride, spatial, layer.dilation, layer.groups)


def _residual(block, x, feat_cache=None, feat_idx=None):
    # Nothing writes to a previous activation. A trailing view suffices for
    # the next chunk, and all views are released at the end of this request.
    h = block.shortcut(x)
    for layer in block.residual:
        if isinstance(layer, vae.CausalConv3d) and feat_cache is not None:
            i = feat_idx[0]
            prior = feat_cache[i]
            tail = x[:,:,-2:]
            if tail.size(2) == 1 and prior is not None:
                tail = torch.cat((prior[:,:,-1:], tail), dim=2)
            x = layer(x, prior)
            feat_cache[i] = tail
            feat_idx[0] += 1
        else:
            x = layer(x)
    return x.add_(h)


@contextmanager
def _kernels(core, mode):
    with ExitStack() as stack:
        if mode not in ('base','split'):
            for m in core.modules():
                if isinstance(m, vae.RMS_norm) and isinstance(m.bias, float) and m.bias == 0:
                    fn = partial(_norm, m)
                elif isinstance(m, vae.Upsample) and m.mode == 'nearest-exact' and m.scale_factor == (2.,2.):
                    fn = _double
                elif isinstance(m, vae.ResidualBlock):
                    fn = partial(_residual, m)
                elif isinstance(m, vae.CausalConv3d):
                    fn = partial(_conv, m, mode == 'pad', mode == 'layout')
                else:
                    continue
                stack.enter_context(patch.object(m, 'forward', fn))
        yield


def _clock(device):
    if device.type == 'cuda':
        torch.cuda.current_stream(device).synchronize()
    return perf_counter()


def _decode(model, z, info, start, emit):
    core = model.model
    if z.ndim != 5 or z.shape[:3] != (1,core.z_dim,3):
        raise ValueError('expected a single 1+4+4 Wan clip')
    core.clear_cache()
    offset, gain = [v.to(z).reshape(1,core.z_dim,1,1,1) for v in model.scale]
    x = core.conv2(z / gain + offset)
    last = start
    parts = []
    for i, count in enumerate((1,4,4)):
        core._conv_idx = [0]
        video = core.decoder(x[:,:,i:i+1], feat_cache=core._feat_map, feat_idx=core._conv_idx)
        expected = (1,3,count,8*z.size(3),8*z.size(4))
        if video.shape != expected:
            raise ValueError(f'expected {expected}, got {tuple(video.shape)}')
        clip = video.clamp_(-1,1)
        finite = torch.isfinite(clip).all()
        rgb = ((clip[0].permute(1,2,3,0).float()+1)*127.5).round().byte().contiguous().cpu().numpy()
        if not bool(finite):
            raise ValueError('non-finite Wan output')
        ready = perf_counter()
        info['chunks_s'].append(ready-last)
        if i == 1:
            info['first4_s'] = ready-start
        if i and emit is not None:
            emit(1 if i == 1 else 5, rgb.copy())
        parts.append(rgb)
        last = ready
    return np.concatenate(parts)


@contextmanager
def apply(model, mode, info, emit=None):
    """Set timing in seconds. emit(start_index, uint8_frames) runs synchronously.

    first4_s is from decoder entry until raw CPU RGB is available, before any
    consumer runs. The original mode exposes all frames at once. Other modes
    expose a group at a time. The first decoded slot is the reconstruction.
    """
    if mode not in MODES:
        raise ValueError(f'unknown Wan mode {mode!r}')
    instance = model.ctx.engine.vae
    if instance.training or instance.model.training:
        raise ValueError('Wan streaming requires an evaluation model')
    old_encode, old_decode = codec.encode, codec.decode
    info.update(mode=mode)
    @torch.no_grad()
    def encode(m, frames):
        if m is not instance:
            return old_encode(m, frames)
        start = _clock(frames.device)
        out = old_encode(m, frames)
        info['encode_s'] = _clock(frames.device)-start
        return out

    @torch.no_grad()
    def decode(m, z):
        if m is not instance:
            return old_decode(m, z)
        info['chunks_s'] = []
        start = _clock(z.device)
        if mode == 'base':
            rgb = old_decode(m, z)
            info['first4_s'] = perf_counter()-start
            info['chunks_s'].append(info['first4_s'])
            if emit is not None:
                for i in (1,5):
                    emit(i, rgb[i:i+4].copy())
        else:
            rgb = _decode(m, z.contiguous().bfloat16(), info, start, emit)
        info['decode_s'] = perf_counter()-start
        return rgb

    with _kernels(instance.model, mode), patch.object(codec,'encode',encode), patch.object(codec,'decode',decode):
        try:
            yield
        finally:
            instance.model.clear_cache()
