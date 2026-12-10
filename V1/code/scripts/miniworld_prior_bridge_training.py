"""Fixed-rho low-time and static-prior bridge losses for a new experiment.

This module does not load data, checkpoints, or an optimizer. A new trainer must
validate the causal origin of every prior and the complete checkpoint ancestry,
freeze the base, and copy both the selected UVE and LoRA states. Existing frozen
training sources remain unchanged.

Both arms use rho=.5 and alternate the two prefix tasks by zero-based step.
The bridge is trained in legacy noise time t=rho*s, so its velocity must be
(clean-endpoint)/rho. The existing warm-start sampler multiplies that velocity
by rho while integrating s downward. Teacher-forced prefixes are training labels
only; inference must replace them with the model's own generated prefix.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from numbers import Integral, Real

import torch
from torch import Tensor

from miniworld_causal_training import forward_causal_prefix


RHO = .5
MODES = ("low_t", "bridge")


def _configuration(mode, rho):
    if mode not in MODES:
        raise ValueError("mode must be low_t or bridge")
    if isinstance(rho, bool) or not isinstance(rho, Real) or not math.isfinite(rho) or float(rho) != RHO:
        raise ValueError("This experiment fixes rho at .5")


def _positive_latent(value, name, frames):
    if (not isinstance(value, Tensor) or value.ndim != 5 or value.shape[2] != frames
            or min(value.shape) < 1 or not value.is_floating_point()):
        raise ValueError(f"{name} must be floating point [B,C,{frames},H,W] with positive dimensions")


def flow_path(clean: Tensor, noise: Tensor, s: Tensor, *, mode: str,
              static_prior: Tensor | None = None, rho: float = RHO):
    """Return (mixed latent, legacy-time velocity label, network time).

    All inputs are FP32, on the same device, and represent one current latent.
    ``s`` is [B] in [0,1], permitting exact endpoint/oracle tests.

    low_t: t=rho*s, z=(1-t)*clean+t*noise, v_t=clean-noise.
    bridge: Q=(1-rho)*prior+rho*noise, z=(1-s)*clean+s*Q,
            v_t=(clean-Q)/rho, with t=rho*s.

    The low_t arm intentionally has no prior input. It retains the ordinary
    flow path and therefore does not match the prior-based inference endpoint.
    This helper expresses the path only; the loss detaches all data inputs.
    """
    _configuration(mode, rho)
    _positive_latent(clean, "clean", 1)
    if (not isinstance(noise, Tensor) or noise.shape != clean.shape
            or noise.device != clean.device):
        raise ValueError("noise must have the same shape/device as clean")
    if (not isinstance(s, Tensor) or tuple(s.shape) != (clean.shape[0],)
            or s.device != clean.device):
        raise ValueError("s must have shape [B] on the latent device")
    if any(value.dtype != torch.float32 for value in (clean, noise, s)):
        raise ValueError("Flow path arithmetic must use FP32")
    if not all(torch.isfinite(value).all() for value in (clean, noise, s)):
        raise ValueError("Nonfinite clean, noise or time")
    if not torch.all((s >= 0) & (s <= 1)):
        raise ValueError("s must be in [0,1]")
    if mode == "low_t":
        if static_prior is not None:
            raise ValueError("The low_t control must not receive a prior")
        time = rho * s
        weight = time[:, None, None, None, None]
        return (1 - weight) * clean + weight * noise, clean - noise, time
    if (not isinstance(static_prior, Tensor) or static_prior.shape != clean.shape
            or static_prior.device != clean.device or static_prior.dtype != torch.float32
            or not torch.isfinite(static_prior).all()):
        raise ValueError("Bridge requires a finite same-shape/device FP32 current prior")
    endpoint = (1 - rho) * static_prior + rho * noise
    weight = s[:, None, None, None, None]
    return (1 - weight) * clean + weight * endpoint, (clean - endpoint) / rho, rho * s


def prior_bridge_flow_loss(net, sample, condition: Tensor, seed: int, *, step: int,
                           mode: str, static_prior: Tensor | None = None,
                           device="cuda", timestep_shift: float = 2.667,
                           rho: float = RHO) -> Tensor:
    """Score only the current future slot, with task = zero-based step % 2.

    ``sample`` needs only target_latents [B,C,3,H,W] and independently encoded
    initial_latent [B,C,1,H,W]. The bridge prior has the full target shape and
    must be FP32; its provenance must be validated by the caller. Only its
    current slot is read: prior slot 0 never replaces the observed seed, and an
    inactive later slot cannot influence the loss. low_t requires prior=None.

    The local generator draws current-slot Gaussian noise, then sigmoid-normal
    s shifted with the existing timestep_shift. Thus A/B with equal seed, step
    and shape share exactly the same noise/time without mutating global RNG.
    Prefix and label tensors are detached; only model parameters can receive
    gradients. A trainer remains responsible for freezing the original base.
    """
    _configuration(mode, rho)
    if (not isinstance(step, Integral) or isinstance(step, bool) or step < 0):
        raise ValueError("step must be a nonnegative integer")
    if (not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed < 2**63):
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
            or tuple(condition.shape[:2]) != (b, 3) or tuple(condition.shape[-2:]) != (h, w)
            or condition.shape[2] < 1 or not condition.is_floating_point()):
        raise ValueError("condition must be floating point [B,3,D,H,W]")
    if mode == "bridge":
        if (not isinstance(static_prior, Tensor) or static_prior.shape != target.shape
                or static_prior.dtype != torch.float32):
            raise ValueError("Bridge requires a full [B,C,3,H,W] FP32 static prior")
    elif static_prior is not None:
        raise ValueError("The low_t control must not receive a prior")
    device = torch.device(device)
    current = int(step % 2) + 1
    # Slice BEFORE transfer and finite checks. Inactive target/prior/condition
    # slots, and the target/prior slot 0, are intentionally never consumed.
    labels = target[:, :, 1:current + 1].detach().to(device=device, dtype=torch.float32)
    observed = initial.detach().to(device=device, dtype=torch.float32)
    cond = condition[:, :current + 1].detach().to(device=device, dtype=torch.float32)
    if not all(torch.isfinite(value).all() for value in (labels, observed, cond)):
        raise ValueError("Nonfinite active label, observed seed or condition")
    prior = (static_prior[:, :, current:current + 1].detach().to(device=device)
             if mode == "bridge" else None)
    clean = labels[:, :, -1:]
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
    s = torch.sigmoid(torch.randn((b,), generator=generator, device=device, dtype=torch.float32))
    shift = float(timestep_shift)
    s = shift * s / (1 + (shift - 1) * s)
    mixed, velocity, time = flow_path(clean, noise, s, mode=mode, static_prior=prior, rho=rho)
    x = torch.cat([observed, labels[:, :, :-1], mixed], dim=2)
    frame_t = torch.zeros((b, current + 1), device=device, dtype=torch.float32)
    frame_t[:, current] = time
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with autocast:
        pred = forward_causal_prefix(net, x, frame_t, cond)
    if not isinstance(pred, Tensor) or pred.shape != x.shape or not torch.isfinite(pred).all():
        raise ValueError("Network returned invalid/nonfinite prefix predictions")
    return (pred[:, :, current:current + 1].float() - velocity).square().mean()
