"""Explicit causal static-frame prior for lower-noise MiniWorld rollouts.

The prior encoder accepts one observed RGB frame, never a future video/latent.
Starting closer to that prior changes the inference distribution; it is an
experimental quality control, not an equivalent substitute for Gaussian starts.
"""
from __future__ import annotations

import hashlib
import math

import torch
from torch import Tensor

from miniworld_sequential_fast import sample_sequential_fast


@torch.inference_mode()
def encode_observed_static_prior(vae, observed_rgb: Tensor, *, latent_frames: int = 3,
                                 device: str | torch.device = "cuda"):
    """Encode copies of the current observation with the original FP32 codec.

    A complete future video is deliberately not accepted by this interface.
    Encoder cost is additional inference work and must be reported separately.
    """
    if (not isinstance(observed_rgb, Tensor) or observed_rgb.ndim != 3
            or observed_rgb.shape[-1] != 3 or observed_rgb.dtype != torch.uint8):
        raise ValueError("Supply exactly one observed uint8 HWC RGB frame")
    if not isinstance(latent_frames, int) or latent_frames < 1:
        raise ValueError("Positive integer latent frame count required")
    if min(observed_rgb.shape[:2]) < 16 or any(d % 16 for d in observed_rgb.shape[:2]):
        raise ValueError("Observed RGB dimensions must be positive multiples of 16")
    if vae.dtype != torch.float32 or any(p.dtype != torch.float32 for p in vae.model.parameters()):
        raise ValueError("Static-prior encoding requires the original FP32 VAE weights and precision")
    if any(isinstance(value, Tensor) and value.dtype != torch.float32 for value in vae.scale):
        raise ValueError("Static-prior latent normalization must retain its original FP32 precision")
    if hasattr(vae.model, "_stream_scale"):
        raise ValueError("Finish the live VAE decode session before encoding a static prior")
    raw_frames = 4 * (latent_frames - 1) + 1
    observed = observed_rgb.detach().cpu().contiguous()
    video = (observed.to(device).permute(2, 0, 1)[None, :, None].float() / 127.5 - 1)
    video = video.repeat(1, 1, raw_frames, 1, 1)
    latent = vae.encode(video)
    expected = (1, 48, latent_frames, observed.shape[0] // 16, observed.shape[1] // 16)
    if latent is None or tuple(latent.shape) != expected or not torch.isfinite(latent).all():
        raise ValueError("Invalid causal static-frame prior from VAE")
    return latent.detach(), {"source": "Current observed RGB repeated; no future image or target latent",
        "observed_rgb_sha256": hashlib.sha256(observed.numpy().tobytes()).hexdigest(),
        "repeated_raw_frames": raw_frames, "latent_frames": latent_frames,
        "encoder_precision": "FP32 weights, FP32 autocast setting, original latent normalization"}


class _ScaledNoiseTimeNet:
    """Apply t=t_start*s and v_s=t_start*v_t without changing KV semantics."""
    def __init__(self, net, t_start):
        self.net, self.t_start = net, t_start

    @property
    def training(self):
        return self.net.training

    def forward_with_cache(self, x, ts, condition, **kwargs):
        velocity, cache = self.net.forward_with_cache(x, ts * self.t_start, condition, **kwargs)
        return velocity * self.t_start, cache


@torch.no_grad()
def sample_causal_warm_start(net, initial_latent: Tensor, condition: Tensor, *,
                             gaussian_noise: Tensor, static_prior: Tensor | None,
                             start_noise_time: float, steps: int, **kwargs):
    """Euler sampling from z(t0)=(1-t0)*static_prior+t0*Gaussian.

    The actual shifted time schedule is t0 times the original shifted schedule.
    All clean prefix cache commits still occur at actual time zero. The observed
    seed is clamped by the existing sampler. At t0=1 the original fast sampler is
    called directly, and the prior can be omitted (including its encoder cost).
    """
    t0 = float(start_noise_time)
    if not math.isfinite(t0) or not 0 < t0 <= 1:
        raise ValueError("Start noise time must be finite and in (0,1]")
    if "noise" in kwargs or "generator" in kwargs:
        raise ValueError("Pass the explicit paired Gaussian through gaussian_noise only")
    if net.training:
        raise ValueError("Call net.eval() before sampling")
    if initial_latent.ndim != 5 or condition.ndim != 5:
        raise ValueError("Initial latent and condition must be rank-five tensors")
    expected = (initial_latent.shape[0], initial_latent.shape[1], condition.shape[1], *initial_latent.shape[-2:])
    if tuple(gaussian_noise.shape) != expected or gaussian_noise.device != initial_latent.device:
        raise ValueError("Paired Gaussian shape/device must match the requested rollout")
    if not torch.isfinite(gaussian_noise).all():
        raise ValueError("Paired Gaussian must be finite")
    if t0 == 1:
        result = sample_sequential_fast(net, initial_latent, condition, noise=gaussian_noise,
                                        steps=steps, **kwargs)
    else:
        if (static_prior is None or tuple(static_prior.shape) != expected
                or static_prior.device != initial_latent.device or not torch.isfinite(static_prior).all()):
            raise ValueError("A finite same-shape causal static prior is required below t=1")
        dtype = initial_latent.dtype
        initial = (1 - t0) * static_prior.detach().to(dtype) + t0 * gaussian_noise.detach().to(dtype)
        result = sample_sequential_fast(_ScaledNoiseTimeNet(net, t0), initial_latent, condition,
                                        noise=initial, steps=steps, **kwargs)
    result.metadata.update({"sampler": "causal_static_prior_euler", "start_noise_time": t0,
        "time_schedule": "start_noise_time times the original shifted schedule",
        "initialization": "Gaussian" if t0 == 1 else "(1-t0)*causal_static_frame_prior+t0*Gaussian",
        "prior_encoder_cost_in_sampler_seconds": False,
        "equivalent_to_original_gaussian_sampler": t0 == 1})
    return result
