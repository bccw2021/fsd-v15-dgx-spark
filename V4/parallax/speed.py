"""Request-local fixed-step optimizations for the pinned V4 Stream path.

Use outside forecast(). No weights, cross-request activations, or model
configuration are modified. GPU bitwise equivalence must be tested on replay.
"""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _square(X, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0.).to(tl.float32)
    tl.store(Out + i, x * x, i < N)


@triton.jit
def _rms(X, Inv, W, Out, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    i = row * D + j
    x = tl.load(X + i, j < D, 0.).to(tl.float32)
    w = tl.load(W + j, j < D, 0.).to(tl.float32)
    inv = tl.load(Inv + row)
    y = (x * inv).to(tl.bfloat16).to(tl.float32) * w
    tl.store(Out + i, y, j < D)


def _query(layer, original, receipt):
    """Keep PyTorch's original FP32 channel reduction, including its order."""
    def forward(x):
        if (not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or x.shape[-1] != 1536 or layer.weight.dtype != x.dtype):
            return original(x)
        receipt['rms'] += 1
        sq = torch.empty_like(x, dtype=torch.float32)
        _square[(triton.cdiv(x.numel(), 1024),)](x, sq, x.numel(), 1024)
        inv = torch.rsqrt(sq.mean(-1, keepdim=True) + layer.eps)
        out = torch.empty_like(x)
        _rms[(x.numel() // 1536,)](x, inv, layer.weight, out, 1536, 2048)
        return out
    return forward


def _constant(original, receipt):
    """Each wrapped layer receives one static text/image K or V per request."""
    cache = []
    def forward(x):
        if cache:
            receipt['reused_context'] += 1
            return cache[0]
        cache.append(original(x))
        return cache[0]
    return forward


@triton.jit
def _rotate(X, R, Y, N: tl.constexpr, CONJ: tl.constexpr, BLOCK: tl.constexpr):
    # Same double-precision arithmetic as V3.continuity.rotary._rotate. Both
    # source and target use the very same target rotation in WanModel.patchify.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0.).to(tl.float64)
    r = tl.load(R + (i % (N // 2)), i < N, 0.).to(tl.float64)
    a, b = tl.split(tl.reshape(x, (BLOCK // 2, 2)))
    c, d = tl.split(tl.reshape(r, (BLOCK // 2, 2)))
    if CONJ:
        d = -d
    y = tl.reshape(tl.join(a*c-b*d, a*d+b*c), (BLOCK,))
    tl.store(Y + i, y.to(tl.float32), i < N)


def _flash(stack, dit, receipt):
    from V3.continuity import rotary
    old = rotary.matrices
    def matrices(phase, freqs, heads):
        if tuple(phase.shape[:2]) != (1, 2688) or heads != 12:
            raise ValueError('expected the 2688-token V4 source/target pair')
        receipt['half_phase'] += 1
        return old(phase[:, :1344], None if freqs is None else freqs[:1344], heads)

    def rotate(x, r, conj=False, mode='fused'):
        if mode!='fused' or x.numel()!=2*r.numel() or not r.is_contiguous():
            raise ValueError('invalid repeated rotation')
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        _rotate[(triton.cdiv(x.numel(),512),)](x.contiguous(), r, out, x.numel(), conj, 512)
        return out

    stack.enter_context(patch.object(rotary,'matrices',matrices))
    stack.enter_context(patch.object(rotary,'rotate',rotate))
    for block in dit.blocks:
        sa, ca = block.self_attn, block.cross_attn
        for norm in (ca.norm_k, ca.norm_k_img):
            stack.enter_context(patch.object(norm,'forward',_constant(norm.forward,receipt)))
        for norm in (sa.norm_q,sa.norm_k,ca.norm_q):
            stack.enter_context(patch.object(norm,'forward',_query(norm,norm.forward,receipt)))


@triton.jit
def _normalize(X, Den, Gamma, Out, SCALE, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(1)
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    i = c * SIZE + j
    x = tl.load(X + i, j < SIZE, 0.).to(tl.float32)
    denom = tl.load(Den + j, j < SIZE, 1.).to(tl.float32)
    w = tl.load(Gamma + c).to(tl.float32)
    # Rounded BF16 intermediates follow div, scalar mul and channel mul.
    y = tl.div_rn(x, denom).to(tl.bfloat16).to(tl.float32)
    z = (y * SCALE).to(tl.bfloat16).to(tl.float32) * w
    tl.store(Out + i, z, j < SIZE)


def _wan(stack, receipt):
    from V4.stream import wan
    original = wan._norm
    def norm(layer, x):
        if (not x.is_cuda or x.dtype != torch.bfloat16 or x.size(0)!=1
                or not layer.channel_first or not x.is_contiguous()
                or not layer.gamma.is_contiguous() or layer.gamma.dtype!=x.dtype):
            return original(layer,x)
        receipt['wan_norm'] += 1
        den = x.norm(p=2,dim=1,keepdim=True).clamp_min_(1.e-12)
        out = torch.empty_like(x)
        size = x.numel() // x.size(1)
        _normalize[(triton.cdiv(size,512),x.size(1))](x,den,layer.gamma,out,layer.scale,size,512)
        return out
    stack.enter_context(patch.object(wan,'_norm',norm))


@contextmanager
def apply(model, mode, receipt):
    """Run a single serialized original or accelerated Stream prediction."""
    if mode not in ('base','flash','wan','both'):
        raise ValueError(mode)
    receipt.update(mode=mode, rms=0, reused_context=0, half_phase=0, wan_norm=0)
    with ExitStack() as stack:
        if mode in ('flash','both'):
            _flash(stack, model.ctx.engine.dit, receipt)
        if mode in ('wan','both'):
            _wan(stack, receipt)
        yield
