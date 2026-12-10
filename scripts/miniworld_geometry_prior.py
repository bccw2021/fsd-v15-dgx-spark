"""Causal CPU forward-view baseline using metric depth and past CAN speed.

This is a diagnostic prior for a Depth Pro 2 + MiniWorld experiment, not a
replacement learned world model. It assumes a static scene, fixed orientation,
and translation along the initial camera's optical +z axis. It cannot infer
turning, independently moving objects or newly revealed surfaces.

Depth Pro 2's streaming cache stores the final observed optical-axis depth at
the RGB image resolution, in metres; it is NOT a low-resolution token grid or
Euclidean range. Positive camera motion maps source z to target z-distance.
The two positive geometric scales enter only as translation_gain/depth_scale;
fix one when calibrating the other on development data.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np


def _array(value: Any) -> np.ndarray:
    """Accept NumPy arrays or tensors without importing a model or CUDA."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _scalar(value: float, name: str, *, positive: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def causal_speed(sample: Mapping[str, Any], max_can_age_s: float = .1) -> dict[str, Any]:
    """Validate the actual CAN acquisition deadline for every observed image."""
    max_age = _scalar(max_can_age_s, "max_can_age_s", positive=True)
    images = _array(sample["history_timestamp_s"]).astype(np.float64)
    can_times = _array(sample["history_speed_timestamp_s"]).astype(np.float64)
    speeds = _array(sample["history_speed_mps"]).astype(np.float64)
    cutoff = float(sample["cutoff_timestamp_s"])
    if images.ndim != 1 or len(images) < 1 or can_times.shape != images.shape or speeds.shape != images.shape:
        raise ValueError("One CAN value and actual CAN timestamp are required per observed image")
    if not math.isfinite(cutoff) or not all(np.isfinite(x).all() for x in (images, can_times, speeds)):
        raise ValueError("Observation times, speeds and cutoff must be finite")
    if np.any(np.diff(images) <= 0) or np.any(np.diff(can_times) < 0):
        raise ValueError("Image times must increase and CAN times cannot reverse")
    tolerance = 1e-6
    if np.any(images > cutoff + tolerance) or abs(float(images[-1]) - cutoff) > tolerance:
        raise ValueError("Observed image history must end at the prediction cutoff")
    age = images - can_times
    if np.any(age < -tolerance) or np.any(age > max_age + tolerance):
        raise ValueError("CAN observation is from the future or exceeds its maximum age")
    if np.any(speeds < 0) or np.any(speeds > 70):
        raise ValueError("CAN speed is outside the validated [0,70] m/s data range")
    return {"speed_mps": float(speeds[-1]), "speed_timestamp_s": float(can_times[-1]),
            "cutoff_timestamp_s": cutoff, "speed_age_s": float(age[-1]),
            "history_observations_checked": len(images), "max_can_age_s": max_age,
            "speed_policy": "latest past CAN value held constant over configured query times"}


def forward_splat(
    rgb: Any,
    depth_m: Any,
    intrinsic: Any,
    *,
    forward_distance_m: float,
    depth_scale: float = 1.,
    min_depth_m: float = 1e-4,
    visibility_atol_m: float = 1e-4,
    visibility_rtol: float = 1e-3,
) -> dict[str, np.ndarray]:
    """Bilinearly forward-splat source pixels, keeping frontmost surfaces.

    Source pixel centres are integer (u,v). Each valid projected point splats
    into up to four adjacent target centres with bilinear weights. A target
    z-buffer first chooses the nearest target depth. Only contributions within
    atol + rtol * z_min of that surface are accumulated, preventing distant
    surfaces from bleeding through occluders. Ties are deterministic. Empty
    target pixels are black with valid=False and target depth +inf.

    A zero translation is exactly the observed RGB, even if depth is invalid:
    direct observation establishes colour visibility without requiring depth.
    Its invalid depth entries remain +inf in the separate depth output.
    """
    image = _array(rgb)
    depth = _array(depth_m).astype(np.float64)
    k = _array(intrinsic).astype(np.float64)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("rgb must be nonempty uint8 [H,W,3]")
    if depth.shape != image.shape[:2]:
        raise ValueError("Metric optical-axis depth must match the RGB pixel grid; no implicit resize")
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("intrinsic must be finite 3x3 with positive focal lengths")
    if not np.array_equal(k[2], [0., 0., 1.]) or k[0, 1] != 0 or k[1, 0] != 0:
        raise ValueError("Expected calibrated zero-skew pinhole intrinsics")
    distance = _scalar(forward_distance_m, "forward_distance_m")
    scale = _scalar(depth_scale, "depth_scale", positive=True)
    minimum = _scalar(min_depth_m, "min_depth_m", positive=True)
    absolute = _scalar(visibility_atol_m, "visibility_atol_m")
    relative = _scalar(visibility_rtol, "visibility_rtol")
    height, width = depth.shape
    with np.errstate(over="ignore", invalid="ignore"):
        source_z = depth * scale
    depth_valid = np.isfinite(source_z) & (source_z > minimum)
    if distance == 0:
        return {"warped_rgb": image.copy(), "valid": np.ones((height, width), dtype=bool),
                "target_depth_m": np.where(depth_valid, source_z, np.inf).astype(np.float32),
                "weight_sum": np.ones((height, width), dtype=np.float32)}

    target_z = source_z - distance
    good = depth_valid & np.isfinite(target_z) & (target_z > minimum)
    yy, xx = np.indices((height, width), dtype=np.float64)
    # Fixed orientation and axial translation cancel fx/fy in the projection;
    # cx/cy remain in the same resized/cropped RGB pixel coordinate system.
    projected_u = np.zeros_like(source_z)
    projected_v = np.zeros_like(source_z)
    projected_u[good] = (xx[good] - k[0, 2]) * source_z[good] / target_z[good] + k[0, 2]
    projected_v[good] = (yy[good] - k[1, 2]) * source_z[good] / target_z[good] + k[1, 2]
    good &= np.isfinite(projected_u) & np.isfinite(projected_v)
    # Clip candidates before integer conversion, avoiding overflow for near
    # camera-plane points. A point up to one pixel outside may still splat in.
    good &= (projected_u > -1) & (projected_u < width) & (projected_v > -1) & (projected_v < height)
    source_indices = np.flatnonzero(good)
    u = projected_u.ravel()[source_indices]
    v = projected_v.ravel()[source_indices]
    x0, y0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    dx, dy = u - x0, v - y0
    target_parts, source_parts, weight_parts = [], [], []
    for xo, yo, weights in ((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)),
                            (0, 1, (1-dx)*dy), (1, 1, dx*dy)):
        tx, ty = x0 + xo, y0 + yo
        inside = (tx >= 0) & (tx < width) & (ty >= 0) & (ty < height) & (weights > 0)
        target_parts.append(ty[inside] * width + tx[inside])
        source_parts.append(source_indices[inside])
        weight_parts.append(weights[inside])
    target_indices = np.concatenate(target_parts)
    source_indices = np.concatenate(source_parts)
    weights = np.concatenate(weight_parts)
    projected_depths = target_z.ravel()[source_indices]
    z_buffer = np.full(height * width, np.inf, dtype=np.float64)
    np.minimum.at(z_buffer, target_indices, projected_depths)
    visible = projected_depths <= z_buffer[target_indices] + absolute + relative * z_buffer[target_indices]
    target_indices, source_indices, weights = target_indices[visible], source_indices[visible], weights[visible]
    accumulated = np.zeros((height * width, 3), dtype=np.float64)
    weight_sum = np.zeros(height * width, dtype=np.float64)
    np.add.at(accumulated, target_indices, image.reshape(-1, 3)[source_indices] * weights[:, None])
    np.add.at(weight_sum, target_indices, weights)
    valid = weight_sum > 0
    accumulated[valid] /= weight_sum[valid, None]
    result = np.rint(accumulated).clip(0, 255).astype(np.uint8).reshape(height, width, 3)
    return {"warped_rgb": result, "valid": valid.reshape(height, width),
            "target_depth_m": z_buffer.astype(np.float32).reshape(height, width),
            "weight_sum": weight_sum.astype(np.float32).reshape(height, width)}


def predict_geometry_prior(
    sample: Mapping[str, Any],
    *,
    future_frames: int = 8,
    fps: float = 10.,
    depth_scale: float = 1.,
    translation_gain: float = 1.,
    fill: str = "current",
    max_can_age_s: float = .1,
    visibility_atol_m: float = 1e-4,
    visibility_rtol: float = 1e-3,
) -> dict[str, Any]:
    """Return seed plus future frames using only observations at the cutoff.

    Reads only rgb[0], depth_m, intrinsic, history_timestamp_s,
    history_speed_timestamp_s, history_speed_mps and cutoff_timestamp_s.
    rgb[1:], future labels, recorded future timestamps and optimized poses are
    never used. Query times are a configured i/fps, not label timestamps.
    """
    _integer(future_frames, "future_frames")
    rate = _scalar(fps, "fps", positive=True)
    scale = _scalar(depth_scale, "depth_scale", positive=True)
    gain = _scalar(translation_gain, "translation_gain")
    if fill not in ("current", "black"):
        raise ValueError("fill must explicitly be 'current' or 'black'")
    # Index before converting so only the observed image is copied to CPU.
    current = _array(sample["rgb"][0])
    observation = causal_speed(sample, max_can_age_s=max_can_age_s)
    times = np.arange(future_frames + 1, dtype=np.float64) / rate
    rendered = [forward_splat(current, sample["depth_m"], sample["intrinsic"],
                             forward_distance_m=observation["speed_mps"] * float(dt) * gain,
                             depth_scale=scale, visibility_atol_m=visibility_atol_m,
                             visibility_rtol=visibility_rtol) for dt in times]
    raw = np.stack([value["warped_rgb"] for value in rendered])
    valid = np.stack([value["valid"] for value in rendered])
    frames = np.where(valid[..., None], raw, current[None]) if fill == "current" else raw.copy()
    return {"frames": frames, "warped_rgb": raw, "valid": valid,
            "target_depth_m": np.stack([value["target_depth_m"] for value in rendered]),
            "metadata": {**observation, "query_offsets_s": times.tolist(), "fps": rate,
                         "future_frames": future_frames, "depth_scale": scale,
                         "translation_gain": gain, "fill": fill,
                         "valid_fraction_by_frame": valid.mean(axis=(1, 2)).tolist(),
                         "visibility_atol_m": float(visibility_atol_m),
                         "visibility_rtol": float(visibility_rtol),
                         "renderer": "bilinear forward splat with nearest-target-depth z-buffer",
                         "depth_contract": "last observed Depth Pro 2 optical-axis metres at the RGB pixel grid",
                         "scale_identifiability": "only translation_gain/depth_scale controls projection; fix one for calibration",
                         "motion_assumption": "static world; constant past CAN speed along initial optical +z; no rotation or object motion",
                         "hole_policy": "explicit validity mask; current pixel copy" if fill == "current" else "explicit validity mask; black"}}
