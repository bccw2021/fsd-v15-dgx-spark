"""Delayed, evaluation-only comma2k19 trajectory references for the replay UI.

This module never calls a model. Its pose estimates must not enter inference.
The caller freezes a prediction at its anchor frame and supplies the actually
reached source frame. Before anchor+80, no reference file is opened. Camera
poses are the dataset's INS/GNSS/Vision fusion estimates, not independently
measured physical ground truth. All calculations use the fixed anchor frame.
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import numpy as np

SCHEMA = "miniworld-online-delayed-trajectory-reference-v1"
COORDINATE = "camera/device origin x forward y left meters"
REFERENCE_KIND = "comma2k19 INS/GNSS/Vision fusion pose estimate; not independent physical ground truth"
NOMINAL_OFFSETS = np.arange(1, 9, dtype=np.float64) * .5
ALIGNMENT_TOLERANCE_S = .025
TIMESTAMP_TOLERANCE_S = 1e-6
RAW_FILES = ("global_pose/frame_times", "global_pose/frame_positions", "global_pose/frame_orientations")


class ReferenceError(ValueError):
    """An explicit reference alignment/data rejection, never an empty score."""


def _frame_index(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ReferenceError(name + " must be a nonnegative integer native frame index")
    return int(value)


def _finite_array(value, shape, name):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise ReferenceError(name + " must contain numeric values") from error
    if result.shape != shape or not np.isfinite(result).all():
        raise ReferenceError(name + " has an invalid shape or nonfinite values")
    return result


def _camera_from_ecef(quaternion):
    """Hamilton wxyz, inverse of device-to-ECEF rotation; matches old labels."""
    q = _finite_array(quaternion, (4,), "anchor orientation")
    norm = float(np.linalg.norm(q))
    if abs(norm - 1.) > .01:
        raise ReferenceError("Orientation quaternion is not approximately unit length")
    w, x, y, z = q / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w)],
                     [2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)],
                     [2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)]], dtype=np.float64)


def trajectory_reference(source_directory, anchor_frame_index, reached_frame_index):
    """Return pending without label IO, or an aligned eight-point reference.

    timestamp_s is the anchor's boot timestamp; future_timestamp_s contains the
    eight actual source timestamps. The fixed target indices are anchor+10*k,
    k=1..8 (20 Hz native video). No interpolation or nearest-window lookup is
    performed. Gaps/invalid poses/out-of-bounds/alignment errors raise explicitly.
    """
    anchor = _frame_index(anchor_frame_index, "anchor_frame_index")
    reached = _frame_index(reached_frame_index, "reached_frame_index")
    if reached < anchor:
        raise ReferenceError("Source playback has not reached the prediction anchor")
    ready_after = anchor + 80
    if reached < ready_after:
        return {"schema": SCHEMA, "status": "pending", "anchor_frame_index": anchor,
                "reached_frame_index": reached, "ready_after_frame_index": ready_after,
                "reference_files_read": False, "reason": "Wait until all eight source trajectory targets have arrived"}

    directory = Path(source_directory)
    arrays, hashes = {}, {}
    for name in RAW_FILES:
        raw = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        try:
            arrays[name] = np.asarray(np.load(io.BytesIO(raw), allow_pickle=False), dtype=np.float64)
        except (ValueError, TypeError, OSError) as error:
            raise ReferenceError("Invalid source array: " + name) from error
    raw_times = arrays[RAW_FILES[0]]
    if raw_times.ndim not in (1, 2) or (raw_times.ndim == 2 and raw_times.shape[1] != 1):
        raise ReferenceError("frame_times must have shape [N] or [N,1]")
    times = raw_times.reshape(-1)
    positions = arrays[RAW_FILES[1]]
    orientations = arrays[RAW_FILES[2]]
    count = len(times)
    if positions.shape != (count, 3) or orientations.shape != (count, 4):
        raise ReferenceError("Frame time/position/orientation lengths or shapes differ")
    if ready_after >= count or reached >= count:
        raise ReferenceError("Anchor, future targets or reached frame exceed this source segment")
    window = slice(anchor, ready_after+1)
    if not all(np.isfinite(value[window]).all() for value in (times, positions, orientations)):
        raise ReferenceError("Nonfinite timestamp or pose within the reference interval")
    if not math.isfinite(float(times[reached])):
        raise ReferenceError("Nonfinite reached-frame timestamp")
    gaps = np.diff(times[window])
    if np.any((gaps < .025 - 1e-7) | (gaps > .075 + 1e-7)):
        raise ReferenceError("Native timestamp gap outside the original 0.025..0.075 s contract")
    norms = np.linalg.norm(orientations[window], axis=1)
    if np.any(np.abs(norms-1.) > .01):
        raise ReferenceError("Invalid orientation quaternion within the reference interval")
    future_indices = anchor + np.arange(1, 9, dtype=np.int64) * 10
    future_times = times[future_indices]
    actual_offsets = future_times - times[anchor]
    alignment_error = actual_offsets - NOMINAL_OFFSETS
    if np.any(np.abs(alignment_error) > ALIGNMENT_TOLERANCE_S + 1e-7):
        raise ReferenceError("Native target timestamps differ from the declared model horizon by more than 0.025 s")
    rotation = _camera_from_ecef(orientations[anchor])
    local = (positions[future_indices] - positions[anchor]) @ rotation.T
    target = local[:, :2] * np.array([1., -1.])
    if not np.isfinite(target).all():
        raise ReferenceError("Nonfinite transformed trajectory")
    return {"schema": SCHEMA, "status": "ready", "anchor_frame_index": anchor,
            "reached_frame_index": reached, "ready_after_frame_index": ready_after,
            "timestamp_s": float(times[anchor]), "reached_timestamp_s": float(times[reached]),
            "future_frame_indices": future_indices.tolist(), "future_timestamp_s": future_times.tolist(),
            "target_xy_m": target.tolist(), "actual_offsets_s": actual_offsets.tolist(),
            "nominal_offsets_s": NOMINAL_OFFSETS.tolist(), "alignment_error_s": alignment_error.tolist(),
            "alignment_tolerance_s": ALIGNMENT_TOLERANCE_S, "coordinate": COORDINATE,
            "reference_kind": REFERENCE_KIND, "reference_files_read": True,
            "source_directory": str(directory.resolve()), "raw_sha256": hashes,
            "reference_policy": "Evaluation only; fixed anchor-camera axes; no future labels supplied to inference",
            "timestamp_note": "Per-frame boot timestamps; independent shutter exposure timestamps unavailable"}


def score_trajectories(driver, reference, speed_mps):
    """Score the already-selected trajectory, keeping oracle diagnostics separate.

    The primary constant-speed baseline uses the driver's declared .5..4 s
    horizon. A second baseline uses the actual reference offsets, making the
    small timing difference explicit. Timestamp mismatches never get aligned by
    nearest neighbor. `selected` must be the model's stored score argmax.
    """
    if driver.get("status") != "ready" or reference.get("status") != "ready":
        raise ReferenceError("Both driver prediction and delayed reference must be ready")
    if reference.get("schema") != SCHEMA or reference.get("coordinate") != COORDINATE:
        raise ReferenceError("Unknown reference coordinate/schema")
    history_times = _finite_array(driver.get("history_timestamp_s"), (4,), "driver history timestamps")
    try:
        anchor_time = float(reference["timestamp_s"])
    except (KeyError, ValueError, TypeError) as error:
        raise ReferenceError("Missing/invalid reference anchor timestamp") from error
    if not math.isfinite(anchor_time) or abs(history_times[-1]-anchor_time) > TIMESTAMP_TOLERANCE_S:
        raise ReferenceError("Driver/reference anchor timestamp mismatch")
    horizons = _finite_array(driver.get("horizon_seconds"), (8,), "driver horizon")
    nominal = _finite_array(reference.get("nominal_offsets_s"), (8,), "reference nominal offsets")
    actual = _finite_array(reference.get("actual_offsets_s"), (8,), "reference actual offsets")
    future_times = _finite_array(reference.get("future_timestamp_s"), (8,), "reference future timestamps")
    alignment = _finite_array(reference.get("alignment_error_s"), (8,), "reference alignment errors")
    if (not np.allclose(horizons, NOMINAL_OFFSETS, rtol=0, atol=1e-9)
            or not np.array_equal(nominal, NOMINAL_OFFSETS)
            or not np.allclose(future_times-anchor_time, actual, rtol=0, atol=1e-9)
            or not np.allclose(alignment, actual-nominal, rtol=0, atol=1e-9)
            or np.any(np.abs(actual-horizons) > ALIGNMENT_TOLERANCE_S+1e-7)):
        raise ReferenceError("Model horizon and reference timing are inconsistent")
    paths = _finite_array(driver.get("trajectories"), (3, 8, 2), "driver trajectories")
    scores = _finite_array(driver.get("scores"), (3,), "driver scores")
    truth = _finite_array(reference.get("target_xy_m"), (8, 2), "reference trajectory")
    selected = driver.get("selected")
    if (isinstance(selected, (bool, np.bool_)) or not isinstance(selected, (int, np.integer))
            or not 0 <= selected < 3 or selected != int(scores.argmax())):
        raise ReferenceError("Stored selected trajectory must equal the model score argmax")
    if isinstance(speed_mps, (bool, np.bool_)):
        raise ReferenceError("Past CAN speed must be a finite nonnegative scalar")
    try:
        speed = float(speed_mps)
    except (ValueError, TypeError) as error:
        raise ReferenceError("Past CAN speed must be a finite nonnegative scalar") from error
    if not math.isfinite(speed) or speed < 0:
        raise ReferenceError("Past CAN speed must be a finite nonnegative scalar")
    speeds = _finite_array(driver.get("history_speed_mps"), (4,), "driver observed speeds")
    speed_times = _finite_array(driver.get("speed_timestamp_s"), (4,), "driver CAN timestamps")
    if abs(speed-speeds[-1]) > 1e-6:
        raise ReferenceError("Baseline speed differs from the driver's latest observed CAN speed")
    if anchor_time-speed_times[-1] < 0 or anchor_time-speed_times[-1] > .1+1e-7:
        raise ReferenceError("Baseline CAN observation is future or stale")
    distances = np.linalg.norm(paths-truth[None], axis=-1)
    ade, fde = distances.mean(axis=-1), distances[:, -1]
    oracle_ade_index = int(ade.argmin())
    oracle_fde_index = int(fde.argmin())
    cv_nominal = np.column_stack((speed*horizons, np.zeros(8)))
    cv_actual = np.column_stack((speed*actual, np.zeros(8)))
    cv_error = np.linalg.norm(cv_nominal-truth, axis=-1)
    cv_actual_error = np.linalg.norm(cv_actual-truth, axis=-1)
    return {"status": "ready", "timestamp_s": anchor_time, "selected": int(selected),
            "top1_ADE_m": float(ade[selected]), "top1_FDE_m": float(fde[selected]),
            "top1_per_horizon_error_m": distances[selected].tolist(),
            "candidate_ADE_m": ade.tolist(), "candidate_FDE_m": fde.tolist(),
            "oracle": {"minADE_m": float(ade[oracle_ade_index]),
                       "FDE_at_minADE_m": float(fde[oracle_ade_index]),
                       "minFDE_m": float(fde[oracle_fde_index]),
                       "minADE_index": oracle_ade_index, "minFDE_index": oracle_fde_index,
                       "note": "Future-label-selected candidate coverage only; not the deployed decision"},
            "CAN_CV_ADE_m": float(cv_error.mean()), "CAN_CV_FDE_m": float(cv_error[-1]),
            "CAN_CV_actual_dt_ADE_m": float(cv_actual_error.mean()),
            "CAN_CV_actual_dt_FDE_m": float(cv_actual_error[-1]),
            "CAN_CV_target_xy_m": cv_nominal.tolist(), "speed_mps": speed,
            "baseline_time_policy": "Primary CAN_CV uses declared model horizon; actual-dt CAN_CV reported separately",
            "actual_offsets_s": actual.tolist(), "nominal_offsets_s": horizons.tolist(),
            "alignment_error_s": alignment.tolist(), "coordinate": COORDINATE,
            "reference_kind": REFERENCE_KIND}
