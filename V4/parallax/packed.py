"""Compact kernels plus FlashRender modulation and Wan norm + SiLU fusion.

No approximated activation. A 128 KiB per-request table contains the result of
the actual CUDA SiLU for every representable 16-bit input, including ±0.
"""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from . import compact

kind = 'accelerator'


@triton.jit
def _affine(X, A, B, Out, SA: tl.constexpr, SB: tl.constexpr, GATE: tl.constexpr,
            BF: tl.constexpr, BLOCK: tl.constexpr):
    # A and B may be views into separate halves of the six-way modulation.
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    half = i // (1344*1536)
    c = i % 1536
    x = tl.load(X + i).to(tl.float32)
    a = tl.load(A + half*SA + c).to(tl.float32)
    if GATE:
        b = tl.load(B + i).to(tl.float32)
        y = x + (a * b).to(tl.bfloat16).to(tl.float32)
    else:
        b = tl.load(B + half*SB + c).to(tl.float32)
        gain = (1. + a).to(tl.bfloat16).to(tl.float32)
        tmp = x * gain
        if BF:
            tmp = tmp.to(tl.bfloat16).to(tl.float32)
        y = tmp + b
    tl.store(Out + i, y)


def _transform(x, a, b, gate):
    out = torch.empty_like(x)
    _affine[(x.numel()//512,)](x,a,b,out,a.stride(0),b.stride(0),gate,
                               x.dtype==torch.bfloat16,512,enable_fp_fusion=False)
    return out


def _valid(x, a, b, gate):
    if (x.shape!=(1,2688,1536) or not x.is_cuda or not x.is_contiguous()
            or x.dtype not in (torch.float32,torch.bfloat16)
            or a.dtype!=torch.bfloat16 or b.dtype!=torch.bfloat16
            or a.shape!=(2,1,1536) or a.stride(2)!=1):
        return False
    return (b.shape==x.shape and b.is_contiguous()) if gate else (
            b.shape==a.shape and b.stride(2)==1)


@triton.jit
def _norm_silu(X, Den, Gamma, Table, Out, SCALE, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(1)
    j = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    i = c*SIZE + j
    x = tl.load(X + i,j < SIZE,0.).to(tl.float32)
    denom = tl.load(Den + j,j < SIZE,1.).to(tl.float32)
    w = tl.load(Gamma + c).to(tl.float32)
    y = tl.div_rn(x,denom).to(tl.bfloat16).to(tl.float32)
    z = ((y*SCALE).to(tl.bfloat16).to(tl.float32)*w).to(tl.bfloat16)
    addr = z.to(tl.uint16,bitcast=True).to(tl.int32)
    tl.store(Out + i,tl.load(Table + addr),j < SIZE)


def _wan(stack, model, receipt):
    from V4.stream import wan
    targets = set()
    for seq in model.ctx.engine.vae.model.modules():
        if isinstance(seq,torch.nn.Sequential):
            for a,b in zip(seq, list(seq)[1:]):
                if (isinstance(a,wan.vae.RMS_norm) and isinstance(a.bias,float)
                        and a.bias==0 and isinstance(b,torch.nn.SiLU) and not b.inplace):
                    targets.add(a)
                    stack.enter_context(patch.object(b,'forward',lambda x:x))

    original = wan._norm
    lookup = None

    def norm(layer,x):
        nonlocal lookup
        if layer not in targets:
            return original(layer,x)
        if (not x.is_cuda or x.dtype!=torch.bfloat16 or not x.is_contiguous()
                or not layer.channel_first or x.size(0)!=1 or layer.gamma.dtype!=x.dtype
                or not layer.gamma.is_contiguous()):
            return F.silu(original(layer,x))
        if lookup is None:
            raw = torch.arange(65536,device=x.device,dtype=torch.int32)
            lookup = F.silu(raw.to(torch.int16).view(torch.bfloat16))
        receipt['wan_norm'] += 1
        receipt['fused_silu'] += 1
        den = x.norm(p=2,dim=1,keepdim=True).clamp_min_(1.e-12)
        out = torch.empty_like(x)
        n = x.numel()//x.size(1)
        _norm_silu[(triton.cdiv(n,512),x.size(1))](x,den,layer.gamma,lookup,out,layer.scale,n,512)
        return out
    stack.enter_context(patch.object(wan,'_norm',norm))


@contextmanager
def apply(model, mode, receipt):
    from V3.vendor import wan_video_dit as dit
    if mode!='packed':
        raise ValueError(mode)
    old_mod, old_gate = dit.modulate, dit.GateModule.forward

    def mod(x,shift,scale):
        if not _valid(x,scale,shift,False):
            return old_mod(x,shift,scale)
        receipt['modulate'] += 1
        return _transform(x,scale,shift,False)

    def gate(layer,x,weight,residual):
        if not _valid(x,weight,residual,True):
            return old_gate(layer,x,weight,residual)
        receipt['gate'] += 1
        return _transform(x,weight,residual,True)

    with compact.apply(model,'compact',receipt), ExitStack() as stack:
        receipt.update(mode=mode,modulate=0,gate=0,fused_silu=0)
        stack.enter_context(patch.object(dit,'modulate',mod))
        stack.enter_context(patch.object(dit.GateModule,'forward',gate))
        _wan(stack,model,receipt)
        yield
