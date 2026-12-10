"""Differentiable image supervision for the fixed rho=.5 bridge experiment.

The frozen flow objective, local RNG draws and alternating causal-prefix tasks
are preserved. Only the active future latent is estimated as Yhat=z+t*v, where
t=rho*s. A frozen FP32 Wan decoder warms its causal cache with detached training
prefix labels under no_grad, then decodes Yhat with gradients. Its four outputs
are supervised against RGB frames 1..4 or 5..8, never the observed frame.

This module loads no data or weights. The caller must validate training-only
data, prior provenance and checkpoint ancestry, and preserve the parent Adam
and RNG states for the matched continuation. LPIPS-Squeeze is the same frozen
backbone used by the declared evaluation metric; this is explicit perceptual
supervision, not independent evidence that the quality gate has been passed.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from numbers import Integral, Real

import torch
from torch import Tensor
from torch.nn import functional as F

from miniworld_causal_training import forward_causal_prefix
from miniworld_prior_bridge_training import RHO, _configuration, _positive_latent, flow_path

RGB_WEIGHT = .05
PERCEPTUAL_WEIGHT = .1
CHARBONNIER_EPS = .001
RGB_SCALES = (1, 2, 4)


def _weight(value, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")


def _frozen_fp32(module, name, device):
    if module.training:
        raise ValueError(f"{name} must be in eval mode")
    for value in module.parameters():
        if value.requires_grad or value.dtype != torch.float32 or value.device != device:
            raise ValueError(f"{name} parameters must be frozen FP32 on {device}")
    for value in module.buffers():
        if value.device != device or (value.is_floating_point() and value.dtype != torch.float32):
            raise ValueError(f"{name} buffers must be FP32 on {device}")


def active_rgb_labels(rgb: Tensor, current: int, batch: int, device) -> Tensor:
    """Select only the four active uint8 labels and map RGB into [-1,1]."""
    if current not in (1, 2) or isinstance(current, bool):
        raise ValueError("current must be future latent 1 or 2")
    if not isinstance(rgb, Tensor) or rgb.dtype != torch.uint8:
        raise ValueError("sample rgb must be uint8")
    if rgb.ndim == 4 and batch == 1:
        rgb = rgb.unsqueeze(0)
    if (rgb.ndim != 5 or tuple(rgb.shape[:2]) != (batch, 9)
            or rgb.shape[-1] != 3 or min(rgb.shape[2:4]) < 4):
        raise ValueError("sample rgb must be [9,H,W,3] or [B,9,H,W,3]")
    start = 1 + (current - 1) * 4
    return (rgb[:, start:start + 4].detach().to(device=device, dtype=torch.float32)
            .permute(0, 4, 1, 2, 3).contiguous() / 127.5 - 1.)


def decode_active_future(vae, observed: Tensor, earlier_labels: Tensor,
                         estimated_clean: Tensor) -> Tensor:
    """Warm a detached prefix, then differentiably decode exactly four frames.

    This deliberately bypasses codec.vae_decode's no_grad decorator and the
    public wrapper's in-place clamp. no_grad (not inference_mode) is required
    for prefix caches that the current differentiable pass needs to save.
    The stream is reset on every call and cleared even if decoding fails.
    Clearing references after forward does not detach the current graph.
    """
    _positive_latent(observed, "observed", 1)
    _positive_latent(estimated_clean, "estimated_clean", 1)
    b, c, _, h, w = observed.shape
    if (observed.shape != estimated_clean.shape or earlier_labels.ndim != 5
            or earlier_labels.shape[2] not in (0, 1)
            or tuple(earlier_labels.shape[:2]) != (b, c)
            or tuple(earlier_labels.shape[-2:]) != (h, w)):
        raise ValueError("Invalid independent seed/current/earlier-label shapes")
    device = estimated_clean.device
    if any(x.dtype != torch.float32 or x.device != device or not torch.isfinite(x).all()
           for x in (observed, earlier_labels, estimated_clean)):
        raise ValueError("Decoder inputs must be finite same-device FP32")
    _frozen_fp32(vae.model, "VAE", device)
    if (not isinstance(vae.scale, (tuple, list)) or len(vae.scale) != 2
            or any(not isinstance(x, Tensor) or x.dtype != torch.float32
                   or x.device != device or x.requires_grad or not torch.isfinite(x).all()
                   for x in vae.scale) or torch.any(vae.scale[1] == 0)):
        raise ValueError("VAE scale must remain the original frozen FP32 tensors")
    with torch.autocast(device.type, enabled=False):
        vae.model.decode_stream_begin(vae.scale)
        try:
            prefix = torch.cat((observed.detach(), earlier_labels.detach()), dim=2)
            with torch.no_grad():
                warm = vae.model.decode_stream_step(prefix)
            if warm.shape[2] != 1 + 4 * earlier_labels.shape[2]:
                raise ValueError("Wan prefix must decode to 1 or 5 RGB frames")
            del prefix, warm
            output = vae.model.decode_stream_step(estimated_clean)
        finally:
            vae.model.decode_stream_end()
    if (output.ndim != 5 or tuple(output.shape[:3]) != (b, 3, 4)
            or output.dtype != torch.float32 or not torch.isfinite(output).all()):
        raise ValueError("Current latent must decode to four finite FP32 RGB frames")
    return output


def image_losses(predicted: Tensor, labels: Tensor, perceptual) -> tuple[Tensor, Tensor]:
    """Equal-weight RGB Charbonnier at scales 1/2/4 and frozen LPIPS.

    Raw decoder output is used by RGB loss so out-of-range values still have
    corrective gradients. LPIPS sees clamped [-1,1] FP32 RGB, without rounding.
    The predicted frame dimension is flattened; all four frames count equally.
    """
    if (predicted.shape != labels.shape or predicted.ndim != 5
            or predicted.shape[1:3] != (3, 4)
            or min(predicted.shape[-2:]) < 4
            or predicted.dtype != torch.float32 or labels.dtype != torch.float32
            or predicted.device != labels.device):
        raise ValueError("Image losses require matching FP32 [B,3,4,H,W]")
    if not torch.isfinite(predicted).all() or not torch.isfinite(labels).all():
        raise ValueError("Nonfinite image loss input")
    if torch.any((labels < -1) | (labels > 1)):
        raise ValueError("RGB labels must be in [-1,1]")
    _frozen_fp32(perceptual, "LPIPS", predicted.device)
    p = predicted.permute(0, 2, 1, 3, 4).reshape(-1, 3, *predicted.shape[-2:])
    y = labels.detach().permute(0, 2, 1, 3, 4).reshape_as(p)
    with torch.autocast(predicted.device.type, enabled=False):
        scales = []
        for scale in RGB_SCALES:
            a = p if scale == 1 else F.avg_pool2d(p, scale, scale)
            b = y if scale == 1 else F.avg_pool2d(y, scale, scale)
            scales.append(((a - b).square() + CHARBONNIER_EPS**2).sqrt().mean())
        rgb_loss = torch.stack(scales).mean()
        perceptual_values = perceptual(p.clamp(-1, 1), y, normalize=False)
        if (not isinstance(perceptual_values, Tensor) or perceptual_values.shape[0] != len(p)
                or not torch.isfinite(perceptual_values).all()):
            raise ValueError("Perceptual network returned invalid/nonfinite values")
        perceptual_loss = perceptual_values.float().mean()
    return rgb_loss, perceptual_loss


def bridge_image_flow_loss(net, sample, condition: Tensor, seed: int, *, step: int,
                           static_prior: Tensor, vae, perceptual, device="cuda",
                           rho: float = RHO, timestep_shift: float = 2.667,
                           rgb_weight: float = RGB_WEIGHT,
                           perceptual_weight: float = PERCEPTUAL_WEIGHT):
    """Return (scalar total loss, detached JSON-safe diagnostics).

    loss=flow + .05*RGB + .1*LPIPS; there is no extra time gate. The natural
    image-gradient factor through Yhat is t=rho*s. Passing both weights zero
    is supported for an exact-flow control check, not a new training arm.
    The caller must NOT wrap this function in no_grad or inference_mode.
    """
    _configuration("bridge", rho)
    _weight(rgb_weight, "rgb_weight"); _weight(perceptual_weight, "perceptual_weight")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Image auxiliary training requires gradient mode")
    if not isinstance(step, Integral) or isinstance(step, bool) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")
    if (not isinstance(timestep_shift, Real) or isinstance(timestep_shift, bool)
            or not math.isfinite(timestep_shift) or timestep_shift <= 0):
        raise ValueError("timestep_shift must be finite and positive")
    target, initial = sample["target_latents"], sample["initial_latent"]
    _positive_latent(target, "target_latents", 3)
    b, c, _, h, w = target.shape
    if (not isinstance(initial, Tensor) or tuple(initial.shape) != (b, c, 1, h, w)
            or not initial.is_floating_point()):
        raise ValueError("initial_latent must be floating point [B,C,1,H,W]")
    if (not isinstance(condition, Tensor) or condition.ndim != 5
            or tuple(condition.shape[:2]) != (b, 3) or condition.shape[2] < 1
            or tuple(condition.shape[-2:]) != (h, w) or not condition.is_floating_point()):
        raise ValueError("condition must be floating point [B,3,D,H,W]")
    if (not isinstance(static_prior, Tensor) or static_prior.shape != target.shape
            or static_prior.dtype != torch.float32):
        raise ValueError("Bridge requires a full [B,C,3,H,W] FP32 static prior")
    device = torch.device(device); current = int(step % 2) + 1
    labels = target[:, :, 1:current + 1].detach().to(device=device, dtype=torch.float32)
    observed = initial.detach().to(device=device, dtype=torch.float32)
    cond = condition[:, :current + 1].detach().to(device=device, dtype=torch.float32)
    prior = static_prior[:, :, current:current + 1].detach().to(device=device)
    if not all(torch.isfinite(value).all() for value in (labels, observed, cond)):
        raise ValueError("Nonfinite active latent label, independent seed or condition")
    rgb_labels = active_rgb_labels(sample["rgb"], current, b, device)
    clean = labels[:, :, -1:]
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
    s = torch.sigmoid(torch.randn((b,), generator=generator, device=device, dtype=torch.float32))
    shift = float(timestep_shift); s = shift * s / (1 + (shift - 1) * s)
    mixed, velocity, time = flow_path(clean, noise, s, mode="bridge", static_prior=prior, rho=rho)
    x = torch.cat([observed, labels[:, :, :-1], mixed], dim=2)
    frame_t = torch.zeros((b, current + 1), device=device, dtype=torch.float32)
    frame_t[:, current] = time
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with autocast:
        pred = forward_causal_prefix(net, x, frame_t, cond)
    if not isinstance(pred, Tensor) or pred.shape != x.shape or not torch.isfinite(pred).all():
        raise ValueError("Network returned invalid/nonfinite prefix predictions")
    predicted_velocity = pred[:, :, current:current + 1].float()
    flow_loss = (predicted_velocity - velocity).square().mean()
    estimated_clean = mixed + time[:, None, None, None, None] * predicted_velocity
    decoded = decode_active_future(vae, observed, labels[:, :, :-1], estimated_clean)
    rgb_loss, perceptual_loss = image_losses(decoded, rgb_labels, perceptual)
    total = flow_loss + float(rgb_weight) * rgb_loss + float(perceptual_weight) * perceptual_loss
    if not torch.isfinite(total):
        raise ValueError("Nonfinite combined image/flow loss")
    first = 1 + (current - 1) * 4
    metrics = {"flow_loss": float(flow_loss.detach()), "rgb_loss": float(rgb_loss.detach()),
        "perceptual_loss": float(perceptual_loss.detach()), "image_weight": 1.,
        "rgb_weight": float(rgb_weight), "perceptual_weight": float(perceptual_weight),
        "image_loss_weighted": float((total - flow_loss).detach()),
        "time": float(time.detach().mean()), "time_min": float(time.detach().min()),
        "time_max": float(time.detach().max()), "s": float(s.detach().mean()),
        "rho": float(rho), "current_slot": current, "raw_frame_indices": list(range(first, first + 4)),
        "decoded_min": float(decoded.detach().min()), "decoded_max": float(decoded.detach().max()),
        "decoded_saturated_fraction": float((decoded.detach().abs() > 1).float().mean())}
    return total, metrics
