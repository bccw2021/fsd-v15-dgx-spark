"""Causal straight-ahead CAN extrapolation for MiniWorld camera conditioning.

RE10K poses have arbitrary SfM scale. ``units_per_meter`` is an explicit
experiment hyperparameter, NOT an established metric conversion. The official
pose loader and released recipe keep raw translations, so this module also
uses ``normalize_trans=False``. Per-rollout translation normalization would
erase the speed difference between positive constant-speed examples.

Camera coordinates follow OpenCV: +x right, +y down, +z forward. We assume
straight motion along the current optical axis, with fixed orientation; this
is a limited hypothesis, not a recovered vehicle-to-camera calibration.
Optimized comma poses, future timestamps and future CAN values are never read.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from miniworld_experiment_condition import condition_for_expanded


def _positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite_scalar(value: float, name: str, *, positive: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def causal_current_speed(sample: Mapping[str, Any], max_can_age_s: float = .1) -> dict[str, Any]:
    """Read the latest speed, validating its per-image acquisition deadline.

    CAN timestamps are required even if a previous cache omitted them. Missing
    provenance must be restored from the hash-checked source NPZ by the caller;
    this function never substitutes image timestamps for CAN timestamps.
    """
    age_limit = _finite_scalar(max_can_age_s, "max_can_age_s", positive=True)
    image_times = torch.as_tensor(sample["history_timestamp_s"], dtype=torch.float64).cpu()
    speed_times = torch.as_tensor(sample["history_speed_timestamp_s"], dtype=torch.float64).cpu()
    speeds = torch.as_tensor(sample["history_speed_mps"], dtype=torch.float64).cpu()
    cutoff = float(sample["cutoff_timestamp_s"])
    if image_times.ndim != 1 or len(image_times) < 1 or speed_times.shape != image_times.shape or speeds.shape != image_times.shape:
        raise ValueError("One speed value and actual CAN timestamp are required per historical image")
    if not math.isfinite(cutoff) or any(not torch.isfinite(value).all() for value in (image_times, speed_times, speeds)):
        raise ValueError("Nonfinite observation timestamp, CAN speed or cutoff")
    if len(image_times) > 1 and (not torch.all(image_times[1:] > image_times[:-1]) or not torch.all(speed_times[1:] >= speed_times[:-1])):
        raise ValueError("Image times must increase and associated CAN times must not reverse")
    tolerance = 1e-6
    if torch.any(image_times > cutoff + tolerance) or abs(float(image_times[-1]) - cutoff) > tolerance:
        raise ValueError("Observed image history must end at the prediction cutoff")
    age = image_times - speed_times
    if torch.any(age < -tolerance) or torch.any(age > age_limit + tolerance):
        raise ValueError("CAN value is from the future or exceeds its allowed age at the associated image")
    if torch.any(speeds < 0) or torch.any(speeds > 70):
        raise ValueError("CAN speed outside validated comma data range [0,70] m/s")
    return {"speed_mps": float(speeds[-1]), "speed_timestamp_s": float(speed_times[-1]),
            "cutoff_timestamp_s": cutoff, "speed_age_s": float(age[-1]),
            "max_can_age_s": age_limit, "history_observations_checked": len(image_times),
            "speed_policy": "last CAN value recorded no later than its observed image; held constant for the rollout"}


def forward_w2c_poses(
    intrinsic: Tensor,
    *,
    height: int,
    width: int,
    raw_frames: int,
    fps: float,
    speed_mps: float,
    units_per_meter: float,
    device: str | torch.device = "cpu",
) -> Tensor:
    """Return [1,T,16]: normalized K4 plus flattened row-major [R|t].

    Queries are the configured times i/fps, including i=0. For forward camera
    center C=(0,0,speed*i/fps*scale), world-to-camera translation is t=-R*C.
    Construct the 3x4 matrix *before* flattening; concatenated R9 followed by
    t3 is not the matrix layout expected by MiniWorld's pose decoder.
    """
    for name, value in (("height", height), ("width", width), ("raw_frames", raw_frames)):
        _positive_integer(value, name)
    fps = _finite_scalar(fps, "fps", positive=True)
    speed = _finite_scalar(speed_mps, "speed_mps")
    scale = _finite_scalar(units_per_meter, "units_per_meter")
    k = torch.as_tensor(intrinsic, device=device, dtype=torch.float32)
    if k.shape != (3, 3) or not torch.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Expected finite 3x3 intrinsics with positive focal lengths")
    if not torch.equal(k[2], k.new_tensor([0., 0., 1.])) or k[0, 1] != 0 or k[1, 0] != 0:
        raise ValueError("MiniWorld K4 interface requires zero skew and homogeneous intrinsics")
    normalized_k = torch.stack([k[0, 0] / width, k[1, 1] / height, k[0, 2] / width, k[1, 2] / height])
    rt = torch.eye(3, 4, device=device, dtype=torch.float32)[None].repeat(raw_frames, 1, 1)
    dt = torch.arange(raw_frames, device=device, dtype=torch.float32) / fps
    rt[:, 2, 3] = -dt * speed * scale
    return torch.cat([normalized_k[None].expand(raw_frames, -1), rt.reshape(raw_frames, 12)], dim=1)[None]


def condition_for_motion(
    sample: Mapping[str, Any],
    *,
    rollout_frames: int,
    units_per_meter: float,
    fps: float = 10.,
    feature_mode: str = "correct",
    donor: Mapping[str, Any] | None = None,
    device: str | torch.device = "cuda",
    max_can_age_s: float = .1,
) -> tuple[Tensor, dict[str, Any]]:
    """Replace static rays with causal CV rays, retaining explicit UVE controls.

    ``rollout_frames`` counts latent frames including the observed seed. Four
    distinct raw query poses go into each future latent; the seed pose repeats
    four times. Feature controls are correct/wrong/zero/none, exactly as in the
    earlier experiment. Wrong features do not replace the recipient's speed.
    Scale 0 is the static control and exactly matches the earlier ray tensor.
    """
    _positive_integer(rollout_frames, "rollout_frames")
    scale = _finite_scalar(units_per_meter, "units_per_meter")
    fps = _finite_scalar(fps, "fps", positive=True)
    observation = causal_current_speed(sample, max_can_age_s=max_can_age_s)
    base = condition_for_expanded(sample, rollout_frames=rollout_frames, mode=feature_mode, donor=donor, device=device)
    h_lat, w_lat = sample["initial_latent"].shape[-2:]
    raw_frames = 4 * (rollout_frames - 1) + 1
    raw = forward_w2c_poses(sample["intrinsic"], height=h_lat * 16, width=w_lat * 16,
                            raw_frames=raw_frames, fps=fps, speed_mps=observation["speed_mps"],
                            units_per_meter=scale, device=device)
    from miniworld.conditioning.poses import downsample_poses_to_latent, compute_ray_encoding
    grouped = downsample_poses_to_latent(raw, rollout_frames)
    rays = compute_ray_encoding(grouped, h_lat, w_lat, freq=15, normalize_trans=False)
    condition = rays if feature_mode == "none" else torch.cat([rays, base[:, :, 720:]], dim=2)
    dt = [index / fps for index in range(raw_frames)]
    distance_m = observation["speed_mps"] * dt[-1]
    metadata = {**observation, "feature_mode": feature_mode, "units_per_meter": scale,
                "scale_status": "explicit experiment hyperparameter; no established metric-to-RE10K SfM conversion",
                "normalize_trans": False, "fps": fps, "query_offsets_s": dt,
                "latent_frames": rollout_frames, "raw_pose_frames": raw_frames,
                "final_forward_distance_m": distance_m, "final_forward_distance_model_units": distance_m * scale,
                "pose_layout": "K4 plus row-major world-to-camera [R|t] 3x4; OpenCV x-right/y-down/z-forward",
                "motion_assumption": "constant latest past CAN speed along initial optical +z, fixed orientation; no turning, acceleration or calibrated camera-to-vehicle extrinsics",
                "future_pose_source": "configured query times and causal constant-speed extrapolation; no observed future poses",
                "latent_pose_groups": [[0, 0, 0, 0]] + [[4 * i - 3, 4 * i - 2, 4 * i - 1, 4 * i] for i in range(1, rollout_frames)]}
    return condition, metadata
