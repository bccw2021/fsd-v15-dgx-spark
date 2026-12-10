"""CPU causal optical-flow baseline from the final two observed RGB images.

This is local Eulerian constant-flow extrapolation, not future optical flow.
The current-to-previous field approximates future-to-current displacement at
the same pixel. This approximation cannot discover future disocclusions,
changing depth, acceleration, nonrigid motion or future illumination.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CV_DEPS = ROOT / ".deps/miniworld-cv"
FARNEBACK = {"pyr_scale": .5, "levels": 3, "winsize": 15, "iterations": 3,
             "poly_n": 5, "poly_sigma": 1.2, "flags": 0}


def load_cv2():
    if str(CV_DEPS) not in sys.path:
        sys.path.insert(0, str(CV_DEPS))
    import cv2
    if cv2.__version__ != "4.12.0":
        raise RuntimeError("This diagnostic pins opencv-python-headless==4.12.0.88 (cv2 4.12.0)")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    return cv2


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _scalar(value, name, positive=False):
    value = float(value)
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def estimate_backward_flow(sample: dict[str, Any], *, max_history_gap_s=.2) -> dict[str, Any]:
    """Estimate current→previous displacement using history_rgb[-1], [-2].

    Requires all four observed image timestamps to precede the cutoff. Does
    not access rgb (which may include targets), future times, poses or speed.
    """
    cv2 = load_cv2()
    history = _array(sample["history_rgb"])
    times = _array(sample["history_timestamp_s"]).astype(np.float64)
    cutoff = float(sample["cutoff_timestamp_s"])
    gap_limit = _scalar(max_history_gap_s, "max_history_gap_s", positive=True)
    if history.dtype != np.uint8 or history.ndim != 4 or history.shape[0] != 4 or history.shape[-1] != 3 or min(history.shape[1:3]) < 32:
        raise ValueError("Four uint8 observed RGB images [4,H,W,3], H/W>=32, are required")
    if times.shape != (4,) or not np.isfinite(times).all() or not math.isfinite(cutoff):
        raise ValueError("Four finite history timestamps and finite cutoff required")
    if np.any(np.diff(times) <= 0) or np.any(np.diff(times) > gap_limit + 1e-6):
        raise ValueError("Historical image timestamps must increase with no large gap")
    if np.any(times > cutoff+1e-6) or abs(float(times[-1])-cutoff) > 1e-6:
        raise ValueError("Historical images must end at, and not exceed, the prediction cutoff")
    current = np.ascontiguousarray(history[-1])
    previous = np.ascontiguousarray(history[-2])
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(current_gray, previous_gray, None, **FARNEBACK)
    if flow.shape != (*current.shape[:2], 2) or not np.isfinite(flow).all():
        raise RuntimeError("Invalid Farneback flow output")
    delta = float(times[-1]-times[-2])
    return {"current_rgb": current.copy(), "backward_flow_px": flow,
            "history_interval_s": delta,
            "metadata": {"cutoff_timestamp_s": cutoff, "history_timestamp_s": times.tolist(),
                         "flow_source_history_indices": [3, 2], "flow_source_time_s": [float(times[-1]), float(times[-2])],
                         "history_interval_s": delta, "farneback_parameters": dict(FARNEBACK),
                         "opencv_version": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
                         "opencv_opencl_enabled": cv2.ocl.useOpenCL(),
                         "current_rgb_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
                         "previous_rgb_sha256": hashlib.sha256(previous.tobytes()).hexdigest(),
                         "flow_direction": "current pixel -> previous pixel; (dx,dy) in image pixels",
                         "flow_rms_px": float(np.sqrt(np.square(flow.astype(np.float64)).mean())),
                         "flow_median_xy_px": np.median(flow.reshape(-1, 2), axis=0).tolist()}}


def remap_with_backward_flow(current_rgb, backward_flow_px, *, displacement_multiplier: float):
    """Sample current RGB at grid + multiplier * past backward flow.

    A negative horizontal displacement samples left of each target position,
    therefore moves a source object to the right in the predicted image.
    Pixels requiring sources outside the observed image are explicitly invalid
    and filled from the current image at the same position.
    """
    cv2 = load_cv2()
    image, flow = _array(current_rgb), _array(backward_flow_px)
    multiplier = _scalar(displacement_multiplier, "displacement_multiplier")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Current image must be uint8 [H,W,3]")
    if flow.shape != (*image.shape[:2], 2) or not np.isfinite(flow).all():
        raise ValueError("Finite backward flow [H,W,2] must match image")
    height, width = image.shape[:2]
    if multiplier == 0 or not np.any(flow):
        return {"frames": image.copy(), "raw": image.copy(), "valid": np.ones((height, width), dtype=bool)}
    yy, xx = np.indices((height, width), dtype=np.float32)
    map_x = xx + flow[..., 0].astype(np.float32) * multiplier
    map_y = yy + flow[..., 1].astype(np.float32) * multiplier
    valid = (map_x >= 0) & (map_x <= width-1) & (map_y >= 0) & (map_y <= height-1)
    raw = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    prediction = np.where(valid[..., None], raw, image)
    return {"frames": prediction, "raw": raw, "valid": valid}


def extrapolate_flow(observation, *, time_gain=1., future_frames=8, fps=10.):
    """Roll out an already estimated causal field without reading sample labels."""
    if isinstance(future_frames, bool) or not isinstance(future_frames, int) or future_frames < 1:
        raise ValueError("future_frames must be a positive integer")
    gain = _scalar(time_gain, "time_gain")
    rate = _scalar(fps, "fps", positive=True)
    delta = _scalar(observation["history_interval_s"], "history_interval_s", positive=True)
    offsets = np.arange(future_frames+1, dtype=np.float64)/rate
    rendered = [remap_with_backward_flow(observation["current_rgb"], observation["backward_flow_px"],
                                         displacement_multiplier=float(dt/delta*gain)) for dt in offsets]
    valid = np.stack([row["valid"] for row in rendered])
    return {"frames": np.stack([row["frames"] for row in rendered]),
            "raw": np.stack([row["raw"] for row in rendered]), "valid": valid,
            "metadata": {**observation["metadata"], "time_gain": gain,
                         "query_offsets_s": offsets.tolist(), "fps": rate, "future_frames": future_frames,
                         "valid_fraction_by_frame": valid.mean((1, 2)).tolist(),
                         "fill": "current pixel where source remap leaves image",
                         "approximation": "Local Eulerian constant flow: current->previous displacement approximates future->current at same pixel; multiplied by nominal query time / measured past interval. No future RGB, pose or time enters estimate."}}


def predict_flow_prior(sample, *, time_gain=1., future_frames=8, fps=10.):
    return extrapolate_flow(estimate_backward_flow(sample), time_gain=time_gain, future_frames=future_frames, fps=fps)
