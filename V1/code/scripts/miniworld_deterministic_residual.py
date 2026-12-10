"""Deterministic causal residual video prediction, separate from flow matching.

Each future latent starts at the current-RGB static prior P, at fixed time .5,
and is predicted as G=P+.5*v. Slot2 always uses the model's own detached slot1
in both DiT and VAE context. There is no Gaussian draw, teacher prefix, Euler
trajectory, or claim of equivalence to rectified-flow training/inference.

This module loads no data or weights. The caller must bind the independent
observed seed and current-RGB prior to causal source records, construct packed
conditions using only the latest available UVE and observed CAN, validate all
training ancestry, and freeze every parameter except the UVE adapter and LoRA.
Conditions are explicit tensors; neither targets nor RGB labels enter rollout.
"""
from __future__ import annotations

from contextlib import nullcontext
from numbers import Integral, Real
import math

import torch
from torch import Tensor

from miniworld_causal_training import forward_causal_prefix
from miniworld_image_auxiliary_training import (
    RGB_WEIGHT, PERCEPTUAL_WEIGHT, active_rgb_labels, decode_active_future, image_losses,
)

TIME = .5
LOSS_KIND = "deterministic_static_prior_residual"


def _time(value):
    if isinstance(value, bool) or not isinstance(value, Real) or float(value) != TIME:
        raise ValueError("Deterministic residual time is fixed at .5")


def _slot(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value not in (1, 2):
        raise ValueError("current_slot must be future latent 1 or 2")


def _weight(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(name + " must be finite and nonnegative")


def _inputs(observed_seed, condition, static_prior, current_slot, device):
    """Validate shapes first; inspect values only in the active causal prefix."""
    _slot(current_slot)
    if (not isinstance(observed_seed, Tensor) or observed_seed.ndim != 5
            or observed_seed.shape[2] != 1 or min(observed_seed.shape) < 1
            or not observed_seed.is_floating_point()):
        raise ValueError("Independent observed seed must be [B,C,1,H,W] floating point")
    b, c, _, h, w = observed_seed.shape
    if (not isinstance(static_prior, Tensor) or tuple(static_prior.shape) != (b, c, 3, h, w)
            or static_prior.dtype != torch.float32):
        raise ValueError("Static prior must be original FP32 [B,C,3,H,W]")
    if (not isinstance(condition, Tensor) or condition.ndim != 5
            or tuple(condition.shape[:2]) != (b, 3) or condition.shape[2] < 1
            or tuple(condition.shape[-2:]) != (h, w) or not condition.is_floating_point()):
        raise ValueError("Condition must be causal packed [B,3,D,H,W]")
    device = torch.device(device)
    observed = observed_seed.detach().to(device=device, dtype=torch.float32)
    # P[0] never substitutes the independently encoded observed seed. For the
    # first task neither future P[2] nor condition[2] is read or validated.
    prior = static_prior[:, :, 1:current_slot + 1].detach().to(device=device)
    cond = condition[:, :current_slot + 1].detach().to(device=device, dtype=torch.float32)
    if any(not torch.isfinite(v).all() for v in (observed, prior, cond)):
        raise ValueError("Nonfinite observed seed, active prior, or condition")
    return observed, cond, prior


def _predict_slot(net, observed, generated_prefix, prior, condition):
    """Pure full-prefix DiT call: no mutable KV cache or in-place latent update."""
    x = torch.cat((observed, generated_prefix, prior), dim=2)
    frame_t = x.new_zeros(x.shape[0], x.shape[2]); frame_t[:, -1] = TIME
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if x.device.type == "cuda" else nullcontext()
    with autocast:
        prediction = forward_causal_prefix(net, x, frame_t, condition)
    if not isinstance(prediction, Tensor) or prediction.shape != x.shape or not torch.isfinite(prediction).all():
        raise ValueError("Network returned invalid/nonfinite prefix velocity")
    velocity = prediction[:, :, -1:].float()
    generated = prior + TIME * velocity
    if not torch.isfinite(generated).all():
        raise ValueError("Nonfinite deterministic residual prediction")
    return generated, velocity


def predict_active_residual(net, observed_seed: Tensor, condition: Tensor, static_prior: Tensor,
                            *, current_slot: int, device="cuda", time: float = TIME):
    """Return (G_current, detached_generated_prefix, v_current, diagnostics).

    This accepts observations only. Slot1 needs one DiT forward. Slot2 first
    regenerates slot1 under no_grad, then uses it at clean prefix time zero in
    a second forward. Prefix tensors are ordinary tensors, not inference-mode
    tensors, so the current pass may safely save them for backward.
    The caller controls gradient mode for the current prediction.
    """
    _time(time)
    observed, cond, prior = _inputs(observed_seed, condition, static_prior, current_slot, device)
    prefix = observed[:, :, :0]
    if current_slot == 2:
        with torch.no_grad():
            prefix, _ = _predict_slot(net, observed, prefix, prior[:, :, :1], cond[:, :2])
        prefix = prefix.detach()
    generated, velocity = _predict_slot(net, observed, prefix, prior[:, :, -1:], cond)
    diagnostics = {"prediction_kind": LOSS_KIND, "time": TIME, "current_slot": int(current_slot),
        "model_forward_calls": int(current_slot), "generated_prefix_latents": int(current_slot - 1),
        "generated_prefix_detached": True, "teacher_prefix": False, "gaussian_noise_used": False,
        "seed_source": "independent observed latent; static-prior slot0 ignored"}
    return generated, prefix, velocity, diagnostics


@torch.no_grad()
def deterministic_residual_rollout(net, observed_seed: Tensor, condition: Tensor, static_prior: Tensor,
                                   *, device="cuda", time: float = TIME):
    """Predict [observed seed,G1,G2] using exactly two full-prefix DiT calls.

    No VAE, labels, sampler cache or latent clamp is hidden in this interface.
    An inference caller decodes the returned tensor with its explicit codec
    precision contract. It must use deterministic eval-mode model behavior.
    """
    if net.training:
        raise ValueError("Use eval mode for deterministic rollout")
    generated, prefix, _, diagnostics = predict_active_residual(net, observed_seed, condition,
        static_prior, current_slot=2, device=device, time=time)
    observed = observed_seed.detach().to(device=device, dtype=torch.float32)
    return torch.cat((observed, prefix, generated), dim=2), diagnostics


def deterministic_residual_loss(net, sample, condition: Tensor, *, step: int,
                                static_prior: Tensor, vae=None, perceptual=None, device="cuda",
                                time: float = TIME, rgb_weight: float = RGB_WEIGHT,
                                perceptual_weight: float = PERCEPTUAL_WEIGHT):
    """Return (loss, JSON-safe metrics), with alternating active future slots.

    Loss = MSE(v,2*(Y-P)) + rgb_weight*RGB + perceptual_weight*LPIPS.
    Only target[current] and that slot's four RGB frames are read as labels.
    All prefixes, including slot2's VAE prefix, are generated from observations.
    Both image losses are computed by the frozen shared helper if either weight
    is nonzero. With both zero, VAE/LPIPS and RGB labels are not accessed.
    This is supervised deterministic residual prediction, not flow matching.
    """
    _time(time); _weight(rgb_weight, "rgb_weight"); _weight(perceptual_weight, "perceptual_weight")
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Residual training requires gradient mode")
    current = int(step % 2) + 1
    observed = sample["initial_latent"]
    generated, prefix, velocity, diagnostics = predict_active_residual(net, observed, condition,
        static_prior, current_slot=current, device=device, time=time)
    target = sample["target_latents"]
    expected = (generated.shape[0], generated.shape[1], 3, *generated.shape[-2:])
    if not isinstance(target, Tensor) or tuple(target.shape) != expected or not target.is_floating_point():
        raise ValueError("Target labels must be floating point [B,C,3,H,W]")
    clean = target[:, :, current:current + 1].detach().to(device=generated.device, dtype=torch.float32)
    if not torch.isfinite(clean).all():
        raise ValueError("Nonfinite active target label")
    prior = static_prior[:, :, current:current + 1].detach().to(device=generated.device)
    target_velocity = (clean - prior) / TIME
    latent_loss = (velocity - target_velocity).square().mean()
    rgb_loss = generated.new_zeros(()); perceptual_loss = generated.new_zeros(())
    decoded = None
    if rgb_weight or perceptual_weight:
        if vae is None or perceptual is None:
            raise ValueError("Image supervision requires the frozen FP32 VAE and perceptual module")
        labels = active_rgb_labels(sample["rgb"], current, generated.shape[0], generated.device)
        seed = observed.detach().to(device=generated.device, dtype=torch.float32)
        decoded = decode_active_future(vae, seed, prefix, generated)
        rgb_loss, perceptual_loss = image_losses(decoded, labels, perceptual)
    total = latent_loss + float(rgb_weight) * rgb_loss + float(perceptual_weight) * perceptual_loss
    if not torch.isfinite(total):
        raise ValueError("Nonfinite deterministic residual loss")
    first = 1 + 4 * (current - 1)
    metrics = {**diagnostics, "loss_kind": LOSS_KIND, "latent_velocity_loss": float(latent_loss.detach()),
        "rgb_loss": float(rgb_loss.detach()), "perceptual_loss": float(perceptual_loss.detach()),
        "rgb_weight": float(rgb_weight), "perceptual_weight": float(perceptual_weight),
        "image_loss_weighted": float((float(rgb_weight)*rgb_loss + float(perceptual_weight)*perceptual_loss).detach()),
        "image_supervision_enabled": decoded is not None, "raw_frame_indices": list(range(first, first+4)),
        "generated_min": float(generated.detach().min()), "generated_max": float(generated.detach().max()),
        "decoded_min": None if decoded is None else float(decoded.detach().min()),
        "decoded_max": None if decoded is None else float(decoded.detach().max()),
        "decoded_saturated_fraction": None if decoded is None else float((decoded.detach().abs()>1).float().mean())}
    return total, metrics
