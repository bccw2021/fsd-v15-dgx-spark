"""Observed shared UVE -> driver inputs, with a separate manifest label sidecar.

No image/weight/file loading or model execution. An inference caller only uses
``window.driver_observations()`` and does not need a supervision row. The row
adapter below is for the existing comma export, not an arbitrary road dataset.
The supplied manifest must have been hash-verified by the caller.

Current comma timestamps are video boot timestamps, NOT shutter exposure
metadata. Trajectories are at the current camera/device origin, x forward and
y left, NOT a calibrated vehicle-center frame. No extrinsics are invented.
The new streamed features have only shape compatibility with old RoadNavDP;
this module does not load its checkpoint or establish learned compatibility.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import re

import torch
from torch import Tensor

from miniworld_shared_uve_contract import SharedUVEWindow, ContractViolation, TOLERANCE_S

SCHEMA = "miniworld-shared-driver-supervision-v1"
NOMINAL_DT_S = tuple(i * .5 for i in range(1, 9))
MAX_HORIZON_DEVIATION_S = .05  # prepare_miniworld_single.choose_windows
XY_FRAME = "current camera/device origin, x forward, y left, meters"
TIMESTAMP_NOTE = "per-video-frame boot timestamps; shutter exposure metadata unavailable"
ACTION_SCALE = .04
MAX_ABS_ACTION = 1.2


def _require(ok, reason, message):
    if not ok:
        raise ContractViolation(reason, message)


def _get(row, name):
    try:
        return row[name]
    except KeyError as error:
        raise ContractViolation("missing_sidecar", "Required manifest supervision/provenance field: " + name) from error


def _tensor(row, name, shape):
    value = torch.as_tensor(_get(row, name), dtype=torch.float64).detach().cpu().clone()
    _require(tuple(value.shape) == shape and bool(torch.isfinite(value).all()),
             "sidecar_shape", name + " has missing or nonfinite values")
    return value


def validate_manifest_contract(contract):
    _require(isinstance(contract, Mapping), "dataset_contract", "Original manifest contract required")
    for key, value in (("trajectory_label_horizon_s", list(NOMINAL_DT_S)),
                       ("xy_frame", XY_FRAME), ("not_vehicle_center", True),
                       ("timestamp_note", TIMESTAMP_NOTE), ("navigation", "unknown")):
        _require(contract.get(key) == value, "dataset_contract", "Unexpected comma contract: " + key)


@dataclass(frozen=True)
class DriverSupervision:
    """Labels and provenance only; never pass this object to a model forward."""
    sample_id: str
    route: str
    recording_day: str
    eval_partition: str
    source_sha256: str
    cutoff_timestamp_s: float
    future_xy_m: Tensor
    future_dt_s: Tensor
    can_cv_xy_m: Tensor
    nominal_dt_s: Tensor
    horizon_deviation_s: Tensor
    trajectory_label_raw_frame_indices: tuple[int, ...]
    label_support_end_timestamp_s: float

    def metadata(self):
        return {"schema": SCHEMA, "sample_id": self.sample_id, "route": self.route,
            "recording_day": self.recording_day, "eval_partition": self.eval_partition,
            "source_sha256": self.source_sha256, "cutoff_timestamp_s": self.cutoff_timestamp_s,
            "future_dt_s": self.future_dt_s.tolist(), "nominal_dt_s": self.nominal_dt_s.tolist(),
            "horizon_deviation_s": self.horizon_deviation_s.tolist(),
            "max_abs_horizon_deviation_s": float(self.horizon_deviation_s.abs().max()),
            "allowed_horizon_deviation_s": MAX_HORIZON_DEVIATION_S,
            "horizon_policy_source": "scripts/prepare_miniworld_single.py:choose_windows",
            "trajectory_label_raw_frame_indices": list(self.trajectory_label_raw_frame_indices),
            "label_support_end_timestamp_s": self.label_support_end_timestamp_s,
            "xy_frame": XY_FRAME, "not_vehicle_center": True,
            "camera_to_vehicle_extrinsics": "not supplied or inferred",
            "timestamp_note": TIMESTAMP_NOTE,
            "can_cv_policy": "latest observed causal CAN speed multiplied by actual future_dt_s; supervision diagnostic only",
            "training_base_policy": "latest observed causal CAN speed multiplied by fixed nominal 0.5..4s; constructed only by training_targets",
            "native_frame_continuity": "inherited from hash-bound exporter; full native timestamp sequence is not in this sidecar",
            "route_support": "one manifest source route; per-future-frame route identity not independently present",
            "model_input": False}


def supervision_from_manifest(window: SharedUVEWindow, row: Mapping, *, manifest_contract) -> DriverSupervision:
    """Validate labels separately, including their identity against observations.

    This reads manifest labels, never cached RGB/target latents. It rejects
    missing labels, crossed routes, unvalidated history, or timing drift rather
    than fabricating positions/frames or substituting video query timestamps.
    """
    _require(isinstance(window, SharedUVEWindow), "observation_contract", "Validated shared observations required")
    _require(isinstance(row, Mapping), "missing_sidecar", "Explicit manifest supervision row required")
    validate_manifest_contract(manifest_contract)
    sid = _get(row, "sample_id"); route = _get(row, "route")
    _require(sid == window.source_id and route == window.scene_id, "sidecar_identity", "Sidecar sample/route must match observed window")
    part = _get(row, "eval_partition")
    _require(part in ("train", "dev"), "sealed_partition", "This helper admits train/dev only")
    _require(_get(row, "split") == ("train" if part == "train" else "val"), "sidecar_identity", "Source split disagrees with explicit partition")
    day = _get(row, "recording_day")
    _require(isinstance(day, str) and bool(day), "sidecar_identity", "Recording day must be explicit")
    source_hash = _get(row, "sha256")
    _require(isinstance(source_hash, str) and re.fullmatch(r"[0-9a-f]{64}", source_hash), "sidecar_identity", "Verified raw source digest required")
    cutoff = float(_get(row, "cutoff_timestamp_s"))
    _require(math.isfinite(cutoff) and abs(cutoff-window.cutoff_timestamp_s) <= TOLERANCE_S,
             "sidecar_identity", "Sidecar cutoff must equal observed cutoff")
    for name, observed in (("history_timestamp_s", window.history_timestamp_s),
                           ("history_speed_timestamp_s", window.history_speed_timestamp_s),
                           ("history_speed_mps", window.history_speed_mps)):
        _require(torch.equal(_tensor(row, name, (4,)), observed), "sidecar_observations", "Sidecar disagrees with validated observations: " + name)
    frame = _get(row, "cutoff_frame_index")
    _require(isinstance(frame, int) and not isinstance(frame, bool) and frame >= 6,
             "frame_provenance", "Integer cutoff native-frame index required")
    _require(_get(row, "history_raw_frame_indices") == [frame-6, frame-4, frame-2, frame],
             "missing_history_frame", "Expected all four current-export history frame indices")
    trajectory = _get(row, "trajectory_label_raw_frame_indices")
    _require(trajectory == [frame+10*i for i in range(1,9)], "missing_label_frame", "Expected all eight current-export trajectory label indices")
    target = _tensor(row, "future_xy_m", (8,2)); actual = _tensor(row, "future_dt_s", (8,))
    cv = _tensor(row, "can_cv_xy_m", (8,2)); nominal = torch.tensor(NOMINAL_DT_S, dtype=torch.float64)
    _require(bool((actual > 0).all() and (torch.diff(actual) > 0).all()), "label_times", "Eight ordered future label times required")
    deviation = actual-nominal
    _require(bool((deviation.abs() <= MAX_HORIZON_DEVIATION_S).all()), "label_time_deviation", "Actual trajectory label timing exceeds original exporter tolerance")
    expected_cv = torch.stack((window.latest_can.speed_mps*actual, torch.zeros_like(actual)), dim=1)
    _require(torch.allclose(cv, expected_cv, rtol=0, atol=1e-9), "label_cv", "CV labels must use latest observed CAN and actual label dt")
    support = float(_get(row, "label_support_end_timestamp_s"))
    _require(math.isfinite(support) and abs(support-(cutoff+float(actual[-1]))) <= TOLERANCE_S,
             "label_support", "Current export support must extend to the fourth-second trajectory label")
    return DriverSupervision(sid, route, day, part, source_hash, cutoff, target, actual, cv,
                             nominal, deviation, tuple(trajectory), support)


def driver_example(window: SharedUVEWindow, *, supervision_row, manifest_contract):
    """Return two separate objects; inference needs only driver_observations()."""
    observations = window.driver_observations()
    sidecar = supervision_from_manifest(window, supervision_row, manifest_contract=manifest_contract)
    return observations, sidecar


def training_targets(window: SharedUVEWindow, sidecar: DriverSupervision):
    """Explicit training-only target transform, matching RoadNavDP action units.

    Nominal base is distinct from the actual-time CV supervision diagnostic.
    No target is resampled or clipped to conceal timing/range violations.
    This builds labels only, and performs no optimizer/model training operation.
    """
    _require(isinstance(sidecar, DriverSupervision) and sidecar.eval_partition == "train",
             "training_partition", "Action construction is restricted to train supervision")
    _require(sidecar.sample_id == window.source_id and sidecar.route == window.scene_id
             and abs(sidecar.cutoff_timestamp_s-window.cutoff_timestamp_s) <= TOLERANCE_S,
             "sidecar_identity", "Training labels must match observed window")
    device = window.driver_rgb_tokens.device
    nominal = sidecar.nominal_dt_s.to(device=device, dtype=torch.float32)
    base = torch.stack((window.latest_can.speed_mps*nominal, torch.zeros_like(nominal)), dim=1)
    target = sidecar.future_xy_m.to(device=device, dtype=torch.float32)
    residual = target-base
    actions = torch.diff(torch.cat((torch.zeros_like(residual[:1]), residual), dim=0), dim=0)*ACTION_SCALE
    _require(bool(torch.isfinite(actions).all()) and float(actions.abs().max()) <= MAX_ABS_ACTION,
             "action_range", "Unclipped residual action exceeds the original RoadNavDP range")
    return {"target": target, "base": base, "actions": actions,
            "cv": sidecar.can_cv_xy_m.to(device=device, dtype=torch.float32),
            "nominal_dt_s": nominal, "actual_label_dt_s": sidecar.future_dt_s.clone()}
