"""Fixed-start supervised noisy endpoint experiment, not multi-time flow.

The full canonical Gaussian epsilon is paired by sample_id and base seed17,
using the same full-shape FP32 local device Generator as existing evaluations.
Q=.5*P+.5*epsilon; at t=.5 predict G=Q+.5*v, supervising v with 2*(Y-Q).
This is neither the original multi-time rectified-flow objective nor mean flow.
No claim of iterative-sampler or cached CUDA bitwise equivalence is made.

Only a detached model-generated slot1 supplies slot2's DiT and VAE context.
The observed seed is independently encoded and always replaces slot0; neither
P[0] nor epsilon[0] enters a model input. Full epsilon is nevertheless checked
against its canonical source, so dropping slot0 *before drawing* is invalid.

No data, weights or files are loaded. Callers must validate causal seed/prior/
condition provenance, data partitions/ancestry, and the trainable parameter
allowlist. The loss freezes neither arbitrary DiT weights nor caller state.
VAE/metric frozen FP32 checks are enforced by the existing image-loss helpers.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
from numbers import Integral

import torch
from torch import Tensor

from miniworld_causal_training import forward_causal_prefix
from miniworld_deterministic_residual import _inputs
from miniworld_image_auxiliary_training import active_rgb_labels, decode_active_future, image_losses

TIME = .5
BASE_SEED = 17
RGB_WEIGHT = .5
PERCEPTUAL_WEIGHT = 1.
LOSS_KIND = "fixed_canonical_gaussian_noisy_endpoint"
NOISE_SOURCE = "sample_seed(sample_id,17); full [1,C,3,H,W] FP32 torch.randn with local generator on execution device"


def canonical_seed(sample_id: str) -> int:
    """Same stable mapping as evaluate_miniworld_expanded.sample_seed(id,17)."""
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("Nonempty observed sample identity required for paired noise")
    return int.from_bytes(hashlib.sha256(f"miniworld-expanded:{BASE_SEED}:{sample_id}".encode()).digest()[:8], "big") % (2**63-1)


def canonical_gaussian(observed_seed: Tensor, *, sample_id: str, device="cuda") -> Tensor:
    """One full fixed draw, including the later-discarded seed slot; no global RNG.

    FP32 CPU/CUDA random draws are device-specific. A CPU draw moved to CUDA is
    not the established CUDA paired noise. Use the eventual execution device.
    This is single-window (batch1), matching the evaluation's sample-ID contract.
    """
    seed = canonical_seed(sample_id)
    if (not isinstance(observed_seed, Tensor) or observed_seed.ndim != 5
            or observed_seed.shape[0] != 1 or observed_seed.shape[2] != 1
            or min(observed_seed.shape) < 1 or not observed_seed.is_floating_point()):
        raise ValueError("Observed seed shape must be floating [1,C,1,H,W]")
    shape = (1, observed_seed.shape[1], 3, *observed_seed.shape[-2:])
    device = torch.device(device)
    return torch.randn(shape, device=device, dtype=torch.float32,
                       generator=torch.Generator(device=device).manual_seed(seed))


def _canonical_noise(observed, gaussian_noise, sample_id):
    expected = canonical_gaussian(observed, sample_id=sample_id, device=observed.device)
    if (not isinstance(gaussian_noise, Tensor) or gaussian_noise.shape != expected.shape
            or gaussian_noise.device != expected.device or gaussian_noise.dtype != torch.float32
            or not torch.equal(gaussian_noise.detach(), expected)):
        raise ValueError("Explicit Gaussian differs from the full canonical FP32 local-device draw")
    # Canonical re-creation verifies every element, including discarded slot0.
    # It incurs one local RNG draw/compare per API call; benchmark this honestly
    # if used later. Neither local generator affects the global RNG state.
    return gaussian_noise.detach()


def _predict(net, observed, prefix, mixed, condition):
    x = torch.cat((observed, prefix, mixed), dim=2)
    frame_t = x.new_zeros((1, x.shape[2])); frame_t[:, -1] = TIME
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if x.device.type == "cuda" else nullcontext()
    with autocast:
        prediction = forward_causal_prefix(net, x, frame_t, condition)
    if not isinstance(prediction, Tensor) or prediction.shape != x.shape or not torch.isfinite(prediction).all():
        raise ValueError("Invalid/nonfinite full-prefix velocity")
    velocity = prediction[:, :, -1:].float()
    generated = mixed + TIME*velocity
    if not torch.isfinite(generated).all():
        raise ValueError("Nonfinite noisy endpoint generation")
    return generated, velocity


def predict_active_noisy_endpoint(net, observed_seed: Tensor, condition: Tensor, static_prior: Tensor,
                                  *, gaussian_noise: Tensor, sample_id: str, current_slot: int,
                                  device="cuda"):
    """Observation-only API -> (G, detached generated prefix, v, Q, metadata).

    Slot1 uses one DiT call. Slot2 uses two: slot1 with no_grad and detached,
    followed by the current differentiable call. Only active prior/condition
    slices are read. There is no target, timestep draw or mutable KV state.
    ``gaussian_noise`` is explicit and must equal canonical_gaussian(...).
    """
    observed, cond, prior = _inputs(observed_seed, condition, static_prior, current_slot, device)
    noise = _canonical_noise(observed, gaussian_noise, sample_id)
    mixed = (1-TIME)*prior + TIME*noise[:, :, 1:current_slot+1]
    prefix = observed[:, :, :0]
    if current_slot == 2:
        with torch.no_grad():
            prefix, _ = _predict(net, observed, prefix, mixed[:, :, :1], cond[:, :2])
        prefix = prefix.detach()
    active_q = mixed[:, :, -1:]
    generated, velocity = _predict(net, observed, prefix, active_q, cond)
    metadata = {"prediction_kind": LOSS_KIND, "current_slot": int(current_slot), "time": TIME,
        "initialization": "Q=.5*P+.5*canonical_Gaussian", "endpoint": "G=Q+.5*v",
        "noise_seed": canonical_seed(sample_id), "noise_base_seed": BASE_SEED,
        "noise_shape": list(noise.shape), "noise_dtype": str(noise.dtype), "noise_device": str(noise.device),
        "noise_source": NOISE_SOURCE, "canonical_noise_verified": True, "paired_noise": True,
        "gaussian_noise_used": True, "noise_seed_slot_discarded": True,
        "generated_prefix_latents": int(current_slot-1), "generated_prefix_detached": True,
        "teacher_prefix": False, "model_forward_calls": int(current_slot), "timestep_draws": 0,
        "seed_source": "independent observed seed; static prior and Gaussian slot0 discarded",
        "objective_scope": "fixed-start supervised endpoint; not original multi-time rectified flow or mean flow"}
    return generated, prefix, velocity, active_q, metadata


@torch.no_grad()
def noisy_endpoint_rollout(net, observed_seed: Tensor, condition: Tensor, static_prior: Tensor,
                           *, gaussian_noise: Tensor, sample_id: str, device="cuda"):
    """Two full-prefix predictions returning independent seed,G1,G2; no VAE."""
    if net.training:
        raise ValueError("Use eval-mode model behavior for endpoint rollout")
    generated, prefix, _, _, metadata = predict_active_noisy_endpoint(net, observed_seed, condition,
        static_prior, gaussian_noise=gaussian_noise, sample_id=sample_id, current_slot=2, device=device)
    observed = observed_seed.detach().to(device=generated.device, dtype=torch.float32)
    return torch.cat((observed, prefix, generated), dim=2), metadata


def noisy_endpoint_loss(net, sample, condition: Tensor, *, step: int, static_prior: Tensor,
                        gaussian_noise: Tensor, vae, perceptual, device="cuda"):
    """MSE(v,2*(Y-Q)) + .5*multiscale RGB Charbonnier + 1*LPIPS.

    Fixed alternating slots (step%2+1). Only after model generation are the
    current clean latent and current four RGB labels selected. Target latent0,
    the other future latent and earlier/future RGB labels never form context.
    RGB is unclamped, while LPIPS consumes clamped, unrounded FP32 RGB through
    the frozen existing metric. This perceptual training is not independent
    evidence of passing the same LPIPS evaluation metric.
    """
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Noisy endpoint loss requires gradient mode")
    current = int(step%2)+1
    observed = sample["initial_latent"]
    generated, prefix, velocity, mixed, metadata = predict_active_noisy_endpoint(net, observed, condition,
        static_prior, gaussian_noise=gaussian_noise, sample_id=sample["sample_id"], current_slot=current, device=device)
    # This is the first label lookup: target values cannot enter either rollout.
    target = sample["target_latents"]
    expected = (generated.shape[0], generated.shape[1], 3, *generated.shape[-2:])
    if not isinstance(target, Tensor) or tuple(target.shape) != expected or not target.is_floating_point():
        raise ValueError("Target labels must be floating [1,C,3,H,W]")
    clean = target[:, :, current:current+1].detach().to(device=generated.device, dtype=torch.float32)
    if not torch.isfinite(clean).all():
        raise ValueError("Nonfinite active clean latent label")
    target_velocity = (clean-mixed)/TIME
    latent_loss = (velocity-target_velocity).square().mean()
    labels = active_rgb_labels(sample["rgb"], current, 1, generated.device)
    decoded = decode_active_future(vae, observed.detach().to(device=generated.device, dtype=torch.float32), prefix, generated)
    rgb_loss, perceptual_loss = image_losses(decoded, labels, perceptual)
    image_loss = RGB_WEIGHT*rgb_loss + PERCEPTUAL_WEIGHT*perceptual_loss
    total = latent_loss+image_loss
    if not torch.isfinite(total):
        raise ValueError("Nonfinite noisy endpoint loss")
    first = 1+4*(current-1)
    metrics = {**metadata, "loss_kind": LOSS_KIND, "target_velocity": "2*(Y-Q)",
        "latent_velocity_loss": float(latent_loss.detach()), "rgb_loss": float(rgb_loss.detach()),
        "perceptual_loss": float(perceptual_loss.detach()), "rgb_weight": RGB_WEIGHT,
        "perceptual_weight": PERCEPTUAL_WEIGHT, "velocity_weight": 1.,
        "image_loss_weighted": float(image_loss.detach()), "raw_frame_indices": list(range(first,first+4)),
        "generated_min": float(generated.detach().min()), "generated_max": float(generated.detach().max()),
        "decoded_min": float(decoded.detach().min()), "decoded_max": float(decoded.detach().max()),
        "decoded_saturated_fraction": float((decoded.detach().abs()>1).float().mean())}
    return total, metrics
