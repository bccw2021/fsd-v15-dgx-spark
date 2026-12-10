"""Independent inference optimization: omit only the unused terminal KV commit.

The frozen miniworld_sequential sampler remains the numerical reference. Every
nonterminal completed chunk is recomputed at t=0 and committed exactly as before.
The final commit has no consumer because this API returns latents, not a live KV
session. Conditions, Euler updates, seeds, callbacks and cache prefixes are
unchanged. Exact equivalence assumes deterministic eval-mode network forwards;
no GPU performance claim is made by this module.
"""

from __future__ import annotations

import time
from typing import Callable

import torch
from torch import Tensor, nn

from miniworld_sequential import SequentialResult, _append_cache, _sync


@torch.no_grad()
def sample_sequential_fast(
    net: nn.Module,
    initial_latent: Tensor,
    condition: Tensor,
    *,
    steps: int,
    chunk_size: int = 2,
    noise: Tensor | None = None,
    generator: torch.Generator | None = None,
    cfg_scale: float = 1.0,
    timestep_shift: float = 1.0,
    use_cache: bool = True,
    on_chunk: Callable[[Tensor, dict], None] | None = None,
) -> SequentialResult:
    """Generate with one observed latent and N Euler updates per new chunk.

    ``condition`` is [B,T,C,H,W], including any packed UVE fields; ``noise``
    when supplied is [B,C_lat,T,H,W]. No future target latents are accepted.
    CFG drops the *entire* condition through MiniWorld's explicit cond_drop.
    ``use_cache=False`` recomputes the full prefix with the identical schedule,
    serving as the correctness reference (not the upstream async sampler).
    The first decoded 2-latent chunk includes 1 observed + 4 new RGB frames.
    Callback receives the completed latent chunk and its timing record.
    """
    if net.training:
        raise ValueError("Call net.eval() before sampling")
    if initial_latent.ndim != 5 or initial_latent.shape[2] != 1:
        raise ValueError("initial_latent must be [B,C,1,H,W]")
    if condition.ndim != 5 or condition.shape[0] != initial_latent.shape[0] or condition.shape[1] < 1:
        raise ValueError("condition must be [B,T,C,H,W] with matching B and positive T")
    if condition.shape[-2:] != initial_latent.shape[-2:] or condition.device != initial_latent.device:
        raise ValueError("Condition and latent grids/devices must match")
    if steps < 1 or chunk_size < 1 or timestep_shift <= 0:
        raise ValueError("steps, chunk_size and timestep_shift must be positive")
    if not torch.isfinite(torch.tensor([cfg_scale, timestep_shift])).all():
        raise ValueError("CFG scale and timestep shift must be finite")
    b, c, _, h, w = initial_latent.shape
    total = condition.shape[1]
    cond = condition.detach().clone()
    shape = (b, c, total, h, w)
    if noise is None:
        z = torch.randn(shape, generator=generator, device=initial_latent.device, dtype=initial_latent.dtype)
    else:
        if tuple(noise.shape) != shape or noise.device != initial_latent.device:
            raise ValueError(f"noise must have shape {shape} on the latent device")
        z = noise.detach().clone().to(initial_latent.dtype)
    z[:, :, :1] = initial_latent
    schedule = torch.linspace(1.0, 0.0, steps + 1, device=z.device, dtype=torch.float32)
    schedule = timestep_shift * schedule / (1 + (timestep_shift - 1) * schedule)
    cache = None
    cache_uncond = None
    forward_calls = 0
    records = []
    drop_all = torch.ones(b, dtype=torch.bool, device=z.device)
    keep_all = torch.zeros(b, dtype=torch.bool, device=z.device)
    _sync(z)
    started = time.perf_counter()

    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        has_new_frames = end > max(start, 1)
        _sync(z)
        chunk_start = time.perf_counter()
        for step in range(steps if has_new_frames else 0):
            frame_t = schedule[step].to(z.dtype).expand(b, end - start).clone()
            if start == 0:
                frame_t[:, 0] = 0
            if use_cache:
                x, y, ts, offset = z[:, :, start:end], cond[:, start:end], frame_t, start
                past, past_uncond = cache, cache_uncond
            else:
                x, y, offset = z[:, :, :end], cond[:, :end], 0
                ts = torch.cat([frame_t.new_zeros(b, start), frame_t], dim=1)
                past = past_uncond = None
            pred, _ = net.forward_with_cache(x, ts, y, past_kv_list=past, current_position_offset=offset, return_kv=False, chunk_size=chunk_size, cond_drop=keep_all)
            forward_calls += 1
            if cfg_scale != 1.0:
                uncond, _ = net.forward_with_cache(x, ts, y, past_kv_list=past_uncond, current_position_offset=offset, return_kv=False, chunk_size=chunk_size, cond_drop=drop_all)
                pred = uncond + cfg_scale * (pred - uncond)
                forward_calls += 1
            pred = pred[:, :, -(end - start):]
            # Upstream trains v = clean - noise while z(t)=(1-t)clean+t*noise.
            # dz/dt = -v, so decreasing noise time requires *subtracting* dt*v.
            z[:, :, start:end] -= (schedule[step + 1] - schedule[step]).to(z.dtype) * pred
            if start == 0:
                z[:, :, :1] = initial_latent
        # Only a later chunk can consume a completed chunk's K/V. Keep every
        # nonterminal commit, including the observed seed when chunk_size=1.
        if use_cache and end < total:
            zeros = z.new_zeros(b, end - start)
            _, new = net.forward_with_cache(z[:, :, start:end], zeros, cond[:, start:end], past_kv_list=cache, current_position_offset=start, return_kv=True, chunk_size=chunk_size, cond_drop=keep_all)
            cache = _append_cache(cache, new)
            forward_calls += 1
            if cfg_scale != 1.0:
                _, new = net.forward_with_cache(z[:, :, start:end], zeros, cond[:, start:end], past_kv_list=cache_uncond, current_position_offset=start, return_kv=True, chunk_size=chunk_size, cond_drop=drop_all)
                cache_uncond = _append_cache(cache_uncond, new)
                forward_calls += 1
        _sync(z)
        now = time.perf_counter()
        record = {"latent_start": start, "latent_end": end, "denoise_steps": steps if has_new_frames else 0, "new_rgb_frames": 4 * (end - max(start, 1)), "chunk_seconds": now - chunk_start, "complete_seconds": now - started}
        records.append(record)
        if on_chunk is not None:
            on_chunk(z[:, :, start:end].clone(), dict(record))
    _sync(z)
    elided_calls = (1 if cfg_scale == 1.0 else 2) if use_cache else 0
    return SequentialResult(z, {"sampler": "sequential_fixed_steps_no_terminal_kv",
        "reference_sampler": "sequential_fixed_steps", "matches_upstream_async": False,
        "use_cache": use_cache, "steps_per_chunk": steps, "chunk_size": chunk_size,
        "history_latents": 1, "cfg_scale": cfg_scale, "timestep_shift": timestep_shift,
        "model_forward_calls": forward_calls,
        "reference_model_forward_calls": forward_calls + elided_calls,
        "terminal_kv_commit_skipped": bool(use_cache),
        "elided_terminal_forward_calls": elided_calls,
        "total_seconds": time.perf_counter() - started, "chunks": records})
