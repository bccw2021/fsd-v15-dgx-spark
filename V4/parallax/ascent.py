"""FlashRender RMS kernel for NGC 25.11 PyTorch 2.10.0a0+b558c986e8.

The float32 reduction layout depends on the PyTorch build and device. Verify
against the sealed reference before using it with another build.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import speed, packed

kind = 'accelerator'


@triton.jit
def _row(X, W, Out, EPS):
    # 1536 float values reduced by 32 lanes, each taking 4 consecutive
    # elements at a time. Preserve the 12-add order of each partial sum,
    # the horizontal 4-way combine and the final 32-way ascending tree.
    j = tl.arange(0,128)
    i = tl.program_id(0)*1536 + j
    items = ()
    sq = tl.full((128,),0.,tl.float32)
    for p in tl.static_range(12):
        v = tl.load(X + i + 128*p)
        items += (v,)
        x = v.to(tl.float32)
        sq += x*x
    even,odd = tl.split(tl.reshape(sq,(64,2)))
    v0,v2 = tl.split(tl.reshape(even,(32,2)))
    v1,v3 = tl.split(tl.reshape(odd,(32,2)))
    # The pinned NGC image reduces with XOR distances 1,2,4,8,16, unlike
    # the default Triton order 16,8,4,2,1. Reverse the five lane-index bits
    # before the reduction. No change in data or approximation to the sum.
    lane = tl.arange(0,32)
    index = ((lane & 1)<<4) | ((lane & 2)<<2) | (lane & 4) | ((lane & 8)>>2) | ((lane & 16)>>4)
    subtotal = tl.gather(((v0+v1)+v2)+v3,index,axis=0)
    total = tl.sum(subtotal,0)
    inv = tl.rsqrt(total*(1./1536.) + EPS)
    for p in tl.static_range(12):
        x = items[p].to(tl.float32)
        w = tl.load(W + j + 128*p).to(tl.float32)
        y = (x*inv).to(tl.bfloat16).to(tl.float32)*w
        tl.store(Out + i + 128*p,y)


def _layer(layer, original, receipt):
    def forward(x):
        if (not x.is_cuda or not x.is_contiguous() or x.shape!=(1,2688,1536)
                or x.dtype!=torch.bfloat16 or layer.weight.dtype!=x.dtype
                or not layer.weight.is_contiguous()):
            return original(x)
        receipt['rms'] += 1
        receipt['ascending_rms'] += 1
        out = torch.empty_like(x)
        _row[(2688,)](x,layer.weight,out,layer.eps,num_warps=1,enable_fp_fusion=False)
        return out
    return forward


@contextmanager
def apply(model,mode,receipt):
    if mode!='ascent':
        raise ValueError(mode)
    with patch.object(speed,'_query',_layer), packed.apply(model,'packed',receipt):
        receipt.update(mode=mode,ascending_rms=0)
        yield
