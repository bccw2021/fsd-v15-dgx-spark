"""Teacher-forced flow training matched to the two sequential rollout tasks.

This module is for training only. In task 1, latent 1 is a ground-truth *label*
used as a teacher-forced clean prefix; an evaluation must replace it with the
model's own generation. No target after the currently predicted latent enters
the network. Original experiment and upstream source files remain unchanged.
"""

from __future__ import annotations

from contextlib import nullcontext
import math
from numbers import Integral

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def forward_causal_prefix(net, x: Tensor, frame_t: Tensor, condition: Tensor) -> Tensor:
    """Differentiable variable-length prefix using the existing MiniWorld layers.

    Upstream ``forward`` assumes the construction-time temporal length, while
    its variable-length ``forward_with_cache`` is decorated with ``no_grad``.
    This equivalent prefix path uses local geometry and RoPE overrides so it
    neither changes module attributes nor invalidates checkpoint recomputation.
    Its block-causal mask and checkpoint mode are identical to upstream forward.
    """
    from miniworld.miniworld import _build_temporal_chunkwise_attn_mask

    b, channels, frames, height, width = x.shape
    p_t, p_h, p_w = net.x_embedder.patch_size
    if p_t != 1 or frames not in (2, 3):
        raise ValueError("Expected a 2- or 3-latent prefix and temporal patch size 1")
    if channels != net.in_channels or (height, width) != tuple(net.x_embedder.input_size[-2:]):
        raise ValueError("Prefix channel/spatial dimensions disagree with the model")
    if height % p_h or width % p_w:
        raise ValueError("Prefix grid must be divisible by the patch dimensions")
    grid_h, grid_w = height // p_h, width // p_w
    tokens_per_frame = grid_h * grid_w
    tokens = net.x_embedder(x)
    n = frames * tokens_per_frame
    if tuple(tokens.shape[:2]) != (b, n):
        raise ValueError("Unexpected patchified prefix shape")
    mask = _build_temporal_chunkwise_attn_mask(n, tokens_per_frame, tokens.device,
                                               tokens.dtype, chunk_size=2)
    frame_ids = torch.arange(n, device=tokens.device, dtype=torch.long) // tokens_per_frame
    drop = torch.zeros(b, dtype=torch.bool, device=tokens.device)
    emb, shared_mod, pose_mod = net._build_conditioning(
        frame_t, condition, b, frames, n, frame_ids, tokens.device, tokens.dtype,
        drop, frame_offset=0,
    )

    def prefix_rope(value):
        return net.feat_rope(value, num_frames_override=frames, start_frame=0)

    for block in net.blocks:
        if net.use_checkpoint:
            tokens = checkpoint(block, tokens, emb, shared_mod, pose_mod,
                                prefix_rope, mask, use_reentrant=True)
        else:
            tokens = block(tokens, emb, shared_mod, pose_mod, prefix_rope, mask)
    tokens = net.final_layer(tokens, emb)
    out = tokens.reshape(b, frames, grid_h, grid_w, p_t, p_h, p_w, net.out_channels)
    out = torch.einsum("nthwpqrc->nctphqwr", out)
    return out.reshape(b, net.out_channels, frames, height, width)


def matched_flow_loss(net, sample, condition: Tensor, seed: int, context_task=None,
                      device="cuda", timestep_shift: float = 2.667) -> Tensor:
    """Predict exactly one future latent with an inference-matched clean prefix.

    Task 0: observed seed at t=0, noisy latent 1, loss only on latent 1.
    Task 1: observed seed and teacher-forced label latent 1 at t=0, noisy latent
    2, loss only on latent 2. ``context_task=None`` chooses 0/1 with the seeded
    local generator; callers may pass an alternating fixed task schedule.

    This retains upstream v=clean-noise, z(t)=(1-t)*clean+t*noise. Labels are
    detached, loss arithmetic is FP32, and only CUDA model computation uses
    BF16 autocast. The sample's stored latent 0 is always ignored in favor of
    the independently encoded observed seed.
    """
    if not isinstance(seed, Integral) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if context_task is not None and (not isinstance(context_task, Integral)
                                    or isinstance(context_task, bool)
                                    or context_task not in (0, 1)):
        raise ValueError("context_task must be 0, 1, or None")
    shift = float(timestep_shift)
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("timestep_shift must be finite and positive")
    target, initial = sample["target_latents"], sample["initial_latent"]
    if not isinstance(target, Tensor) or target.ndim != 5 or target.shape[2] != 3:
        raise ValueError("target_latents must have shape [B,C,3,H,W]")
    if min(target.shape) < 1 or not target.is_floating_point():
        raise ValueError("target_latents must be floating point with positive dimensions")
    b, c, _, h, w = target.shape
    if not isinstance(initial, Tensor) or tuple(initial.shape) != (b, c, 1, h, w) or not initial.is_floating_point():
        raise ValueError("initial_latent must have shape [B,C,1,H,W] and be floating point")
    if (not isinstance(condition, Tensor) or condition.ndim != 5
            or tuple(condition.shape[:2]) != (b, 3) or tuple(condition.shape[-2:]) != (h, w)
            or condition.shape[2] < 1 or not condition.is_floating_point()):
        raise ValueError("condition must be floating point [B,3,D,H,W]")
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    task = int(torch.randint(2, (), generator=generator, device=device)) if context_task is None else int(context_task)
    current = task + 1
    # Select the prefix before transfer/validation: neither values nor NaNs in
    # future target/condition slots can affect task 0. Target slot 0 is unused.
    labels = target[:, :, 1:current + 1].detach().to(device=device, dtype=torch.float32)
    observed = initial.detach().to(device=device, dtype=torch.float32)
    cond = condition[:, :current + 1].to(device=device, dtype=torch.float32)
    if not torch.isfinite(labels).all() or not torch.isfinite(observed).all() or not torch.isfinite(cond).all():
        raise ValueError("Nonfinite value in the active target/observed/condition prefix")
    clean = labels[:, :, -1:]
    noise = torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
    t = torch.sigmoid(torch.randn((b,), generator=generator, device=device, dtype=torch.float32))
    t = shift * t / (1. + (shift - 1.) * t)
    mixed = (1. - t[:, None, None, None, None]) * clean + t[:, None, None, None, None] * noise
    x = torch.cat([observed, labels[:, :, :-1], mixed], dim=2)
    frame_t = torch.zeros((b, current + 1), device=device, dtype=torch.float32)
    frame_t[:, current] = t
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with autocast:
        pred = forward_causal_prefix(net, x, frame_t, cond)
    if pred.shape != x.shape or not torch.isfinite(pred).all():
        raise ValueError("Network returned invalid/nonfinite prefix predictions")
    return (pred[:, :, current:current + 1].float() - (clean - noise)).square().mean()
