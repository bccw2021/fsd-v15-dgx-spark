"""Use one output allocation for temporal concatenation and spatial borders.

The unchanged BF16 conv3d still receives an explicitly padded contiguous
NCTHW tensor. Both encoder and decoder are covered. Do not carry caches
between predictions.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import speed

kind = 'accelerator'


@triton.jit
def _border(X, History, Out, PriorC, PriorT,
            H: tl.constexpr, W: tl.constexpr, T: tl.constexpr, BLOCK: tl.constexpr):
    # Each program covers consecutive pixels in one channel and time plane.
    ct = tl.program_id(1)
    c = ct // (T + 2)
    t = ct % (T + 2)
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = j // (W + 2) - 1
    x = j % (W + 2) - 1
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    offset = y * W + x
    if t >= 2:
        pixel = tl.load(X + (c*T + t-2) * H * W + offset, inside, 0.)
    else:
        # A one-frame history is right-aligned. The older slot stays zero.
        u = t + PriorT - 2
        pixel = tl.load(History + c * PriorC + u * H * W + offset, inside & (u >= 0), 0.)
    tl.store(Out + ct * (H+2) * (W+2) + j, pixel, j < (H+2)*(W+2))


def _supported(layer, x, cache):
    return (tuple(layer._padding) == (1,1,1,1,2,0) and x.ndim==5 and x.size(0)==1
            and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
            and cache is not None and cache.ndim==5 and x.device==cache.device
            and x.dtype==cache.dtype and x.shape[:2]==cache.shape[:2]
            and x.shape[-2:]==cache.shape[-2:] and cache.size(2) in (1,2)
            and cache.stride()[-3:] == x.stride()[-3:]
            and x.size(2) in (1,2,4))


def _pack(x, cache):
    n,c,t,h,w = x.shape
    out = x.new_empty((n,c,t+2,h+2,w+2))
    _border[(triton.cdiv((h+2)*(w+2),512),c*(t+2))](
        x, cache, out, cache.stride(1), cache.size(2), h, w, t, 512)
    return out


@contextmanager
def apply(model, mode, receipt):
    from V4.stream import wan
    if mode!='compact':
        raise ValueError(mode)
    original = wan._conv

    def conv(layer, implicit, layout, x, cache_x=None):
        if implicit or layout or not _supported(layer,x,cache_x):
            return original(layer,implicit,layout,x,cache_x)
        receipt['packed'] += 1
        receipt['avoided_cat_bytes'] += (x.numel()+cache_x.numel())*x.element_size()
        padded = _pack(x,cache_x)
        return torch.nn.functional.conv3d(padded,layer.weight,layer.bias,layer.stride,
                                          (0,0,0),layer.dilation,layer.groups)

    with speed.apply(model,'both',receipt), patch.object(wan,'_conv',conv):
        receipt.update(mode=mode,packed=0,avoided_cat_bytes=0)
        yield
