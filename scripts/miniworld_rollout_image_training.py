"""Experimental endpoint-image training helper; no runner or experiment choice.

The observation-only API integrates the real eight-step rho=.5 bridge schedule.
Only the last two steps of the active block retain gradients. A preceding block
is generated entirely under no_grad, then detached for BOTH DiT and VAE prefix.
This is a truncated endpoint gradient, not full rollout backpropagation.

Every DiT call recomputes its causal full prefix. Mathematical agreement with
cached inference does not imply bitwise agreement on CUDA; that needs a later
paired GPU preflight. Existing frozen samplers and training helpers are intact.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
from numbers import Integral, Real

import torch
from torch import Tensor

from miniworld_causal_training import forward_causal_prefix
from miniworld_image_auxiliary_training import active_rgb_labels, decode_active_future, image_losses
from miniworld_prior_bridge_training import prior_bridge_flow_loss

STEPS = 8
GRADIENT_STEPS = 2
RHO = .5
TIMESTEP_SHIFT = 2.667


@dataclass
class CurrentRollout:
    endpoint: Tensor
    observed: Tensor
    generated_prefix: Tensor
    metadata: dict


def _seed_shape(initial_latent):
    if (not isinstance(initial_latent, Tensor) or initial_latent.ndim != 5
            or initial_latent.shape[2] != 1 or min(initial_latent.shape) < 1
            or initial_latent.dtype != torch.float32):
        raise ValueError("Independent observed seed must be FP32 [B,C,1,H,W]")
    return tuple(initial_latent.shape)


def _slot(current_slot):
    if isinstance(current_slot, bool) or not isinstance(current_slot, Integral) or current_slot not in (1, 2):
        raise ValueError("current_slot must be future latent1 or2")
    return int(current_slot)


def _seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
        raise ValueError("Local Gaussian seed must be an integer in [0,2**63)")


def make_rollout_noise(initial_latent: Tensor, seed: int, *, device="cuda") -> Tensor:
    """Explicit local-generator Gaussian for the fixed three-latent observation API.

    Shape is derived from the observed seed, never a target tensor. No global
    RNG state is consumed. Slot0 is generated for consistent shape but ignored.
    """
    b, c, _, h, w = _seed_shape(initial_latent)
    _seed(seed)
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    return torch.randn((b, c, 3, h, w), generator=generator, device=device, dtype=torch.float32)


def actual_schedule(device="cpu") -> Tensor:
    """Nine FP32 noise-time boundaries; evaluate the first eight, finish at zero."""
    s = torch.linspace(1., 0., STEPS + 1, device=device, dtype=torch.float32)
    s = TIMESTEP_SHIFT * s / (1. + (TIMESTEP_SHIFT - 1.) * s)
    return RHO * s


def _integrate_current(net, observed, earlier, condition, endpoint, times, *, keep_grad_steps):
    """Out-of-place Euler integration with immutable, detached past latents."""
    current_slot = 1 + earlier.shape[2]
    z = endpoint.detach()
    for index in range(STEPS):
        # no_grad instead of inference_mode: these values later enter autograd.
        context = nullcontext() if index >= STEPS - keep_grad_steps else torch.no_grad()
        with context:
            x = torch.cat((observed, earlier, z), dim=2)
            frame_t = torch.zeros((x.shape[0], current_slot + 1), device=x.device, dtype=torch.float32)
            frame_t[:, current_slot] = times[index]
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if x.device.type == "cuda" else nullcontext()
            with autocast:
                all_velocity = forward_causal_prefix(net, x, frame_t, condition[:, :current_slot + 1])
            if all_velocity.shape != x.shape or not torch.isfinite(all_velocity).all():
                raise ValueError("Invalid finite-prefix velocity prediction")
            velocity = all_velocity[:, :, current_slot:current_slot + 1].float()
            z = z + (times[index] - times[index + 1]) * velocity
    if z.dtype != torch.float32 or not torch.isfinite(z).all():
        raise ValueError("Nonfinite or non-FP32 rollout endpoint")
    return z


def rollout_current_endpoint(net, initial_latent: Tensor, condition: Tensor, *,
                             static_prior: Tensor, gaussian_noise: Tensor,
                             current_slot: int, device="cuda") -> CurrentRollout:
    """Observation-only generation API: no RGB labels or target latents accepted.

    Input temporal suffixes beyond current_slot are not transferred or examined.
    Prior/noise slot0 never replaces the independently encoded observed seed.
    Prefix values are detached, while fresh full-prefix model processing remains
    differentiable in the last two steps, including its parameterized past K/V.
    Gradients never flow through generation of the preceding block.
    """
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Endpoint helper requires gradient mode outside its no_grad prefix")
    current_slot = _slot(current_slot)
    b, c, _, h, w = _seed_shape(initial_latent)
    if (not isinstance(condition, Tensor) or condition.ndim != 5
            or condition.shape[0] != b or condition.shape[1] < current_slot + 1
            or condition.shape[2] < 1 or tuple(condition.shape[-2:]) != (h, w)
            or condition.dtype != torch.float32):
        raise ValueError("Condition must be FP32 [B,T,D,H,W] with the active causal prefix")
    for value in (static_prior, gaussian_noise):
        if (not isinstance(value, Tensor) or value.ndim != 5
                or tuple(value.shape[:2]) != (b, c) or value.shape[2] < current_slot + 1
                or tuple(value.shape[-2:]) != (h, w) or value.dtype != torch.float32):
            raise ValueError("Prior/noise must be FP32 [B,C,T,H,W] covering the active prefix")
    device = torch.device(device)
    observed = initial_latent.detach().to(device=device)
    cond = condition[:, :current_slot + 1].detach().to(device=device)
    # Slice before finite checks, including exclusion of the unused prior seed.
    prior = static_prior[:, :, 1:current_slot + 1].detach().to(device=device)
    noise = gaussian_noise[:, :, 1:current_slot + 1].detach().to(device=device)
    if not all(torch.isfinite(v).all() for v in (observed, cond, prior, noise)):
        raise ValueError("Nonfinite active observation/prior/Gaussian/condition")
    times = actual_schedule(device)
    earlier = observed[:, :, :0]
    if current_slot == 2:
        first_endpoint = (1. - RHO) * prior[:, :, :1] + RHO * noise[:, :, :1]
        earlier = _integrate_current(net, observed, earlier, cond[:, :2], first_endpoint,
                                     times, keep_grad_steps=0).detach()
    endpoint = (1. - RHO) * prior[:, :, -1:] + RHO * noise[:, :, -1:]
    result = _integrate_current(net, observed, earlier, cond, endpoint, times,
                                keep_grad_steps=GRADIENT_STEPS)
    return CurrentRollout(result, observed, earlier, {
        "current_slot":current_slot, "steps_per_block":STEPS, "rho":RHO,
        "timestep_shift":TIMESTEP_SHIFT, "actual_noise_time":times.detach().cpu().tolist(),
        "model_forward_calls":STEPS * current_slot, "gradient_model_forward_calls":GRADIENT_STEPS,
        "gradient_step_indices":[6,7], "generated_prefix_latents":current_slot - 1,
        "prefix_source":"independent observed seed plus model-generated detached earlier latent",
        "target_latents_read_by_generation":False, "kv_cache_used":False,
        "cuda_cached_sampler_bitwise_equivalence_claimed":False,
        "gradient_scope":"Last2 current steps only; no gradients through first6 or previous block generation"})


def rollout_image_losses(net, initial_latent: Tensor, condition: Tensor, *,
                         static_prior: Tensor, gaussian_noise: Tensor, current_slot: int,
                         rgb_labels: Tensor, vae, perceptual, device="cuda"):
    """Attach four current RGB labels only AFTER observation-only generation."""
    generated = rollout_current_endpoint(net, initial_latent, condition, static_prior=static_prior,
        gaussian_noise=gaussian_noise, current_slot=current_slot, device=device)
    decoded = decode_active_future(vae, generated.observed, generated.generated_prefix, generated.endpoint)
    labels = active_rgb_labels(rgb_labels, current_slot, initial_latent.shape[0], decoded.device)
    rgb, lpips = image_losses(decoded, labels, perceptual)
    first = 1 + (current_slot - 1) * 4
    metadata = {**generated.metadata, "raw_frame_indices":list(range(first, first+4)),
        "rgb_loss":float(rgb.detach()), "perceptual_loss":float(lpips.detach()),
        "decoded_min":float(decoded.detach().min()), "decoded_max":float(decoded.detach().max()),
        "decoded_saturated_fraction":float((decoded.detach().abs()>1).float().mean()),
        "decoder_prefix":"Same detached generated latent prefix as DiT; frozen FP32 original VAE"}
    return rgb, lpips, metadata


def bridge_fm_with_rollout_images(net, sample, condition: Tensor, seed: int, *, step: int,
                                 static_prior: Tensor, vae, perceptual,
                                 rgb_weight: float, perceptual_weight: float, device="cuda"):
    """Optional independent original-FM branch plus actual-rollout image losses.

    The original GT bridge/teacher prefix is used ONLY to compute the separate
    FM label loss. It never becomes a prefix/state in the image rollout. This
    helper freezes no choice of image weights or training budget; a future
    independent experiment must decide them and bind its provenance explicitly.
    """
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    _seed(seed)
    for weight in (rgb_weight, perceptual_weight):
        if isinstance(weight,bool) or not isinstance(weight,Real) or not math.isfinite(weight) or weight < 0:
            raise ValueError("Image weights must be finite and nonnegative")
    current_slot = int(step % 2) + 1
    # Separate local RNG draws: neither branch consumes global RNG or the
    # other's generator. FM retains the original current-slot draws unchanged.
    fm = prior_bridge_flow_loss(net, sample, condition, seed, step=step, mode="bridge",
        static_prior=static_prior, device=device, timestep_shift=TIMESTEP_SHIFT, rho=RHO)
    gaussian = make_rollout_noise(sample["initial_latent"],seed,device=device)
    rgb, lpips, metadata = rollout_image_losses(net, sample["initial_latent"], condition,
        static_prior=static_prior, gaussian_noise=gaussian, current_slot=current_slot,
        rgb_labels=sample["rgb"], vae=vae, perceptual=perceptual, device=device)
    total = fm + float(rgb_weight)*rgb + float(perceptual_weight)*lpips
    if not torch.isfinite(total): raise ValueError("Nonfinite combined FM/rollout loss")
    metadata.update(flow_loss=float(fm.detach()), rgb_weight=float(rgb_weight),
        perceptual_weight=float(perceptual_weight), flow_weight=1., noise_seed=int(seed),
        total_model_forward_calls=metadata["model_forward_calls"]+1,
        total_gradient_model_forward_calls=GRADIENT_STEPS+1,
        fm_prefix_policy="GT teacher prefix is restricted to separate original bridge FM; not image generation")
    return total, metadata
