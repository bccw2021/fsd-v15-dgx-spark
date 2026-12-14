"""Causal single-front-camera inputs and frozen joint driving for V3.

Drive().predict("curve-04") uses the same 16 observations as V2. The driving
head gets four group endpoints. The renderer gets the last four consecutive
observations, including the cutoff. No future observations or video model.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time

import numpy as np
import torch

from scripts.depthpro2_streaming_uve import StreamingDepthPro2UVE
from V2.atlas_views.driver_link import driver_history, road_source
from V2.atlas_views.inputs import ROOT, observations, sha
from V2.atlas_views.joint import joint_prediction
from V2.shared_driver import SharedDriver


WIDE = ROOT / "runs/v2-camera-wide-20261213/wide"
MARGIN = 192


@dataclass(frozen=True)
class DriveShot:
    """One cutoff. Images are HWC uint8. K is in pixel-centre coordinates.

    Feature and optical-axis depth tensors are FP32 on the inference device,
    aligned to the central 448×256 crop. Infinite depth is invalid. The native
    band extends the crop by 192 columns on either side, with the same fx, fy.
    Driver paths use x forward, y left in metres at the cutoff camera origin.
    poses_m maps each OpenCV camera into the cutoff camera, in metres, at
    0, 0.1, ..., 0.8 s. driver retains V2's original camera scale metadata.
    """
    history_rgb: np.ndarray
    history_wide_rgb: np.ndarray
    history_times_s: np.ndarray
    history_speed_mps: np.ndarray
    K: np.ndarray
    wide_K: np.ndarray
    history_feature: torch.Tensor
    history_depth_m: torch.Tensor
    driver: dict
    poses_m: np.ndarray

    @property
    def rgb(self):
        return self.history_rgb[-1]

    @property
    def wide_rgb(self):
        return self.history_wide_rgb[-1]

    @property
    def feature(self):
        return self.history_feature[-1].unsqueeze(0)

    @property
    def depth_m(self):
        return self.history_depth_m[-1]


def replay_cases():
    """Return the 23 original and 24 curve windows from the observation index."""
    return [row for row in json.loads((WIDE / "index.json").read_text())
            if row["split"] == "replay"]


def _observed(source):
    if not isinstance(source, str) or not source:
        raise ValueError("Expected a road clip key or day/night alias")
    if not road_source(source):
        source = "ds-" + source
    obs = observations(source)
    hist = driver_history(source, obs)
    matches = [row for row in replay_cases() if row["key"] == hist.key]
    path = WIDE / f"{hist.key}.npz"
    if len(matches) != 1 or matches[0]["anchor"] != hist.ids[-1] or sha(path) != matches[0]["sha256"]:
        raise ValueError(f"Missing or mismatched wide history for {hist.key}")
    # This archive stores K for its centre crop, even though rgb is wider.
    with np.load(path, allow_pickle=False) as data:
        wide = data["rgb"]
        if (wide.shape != (4, 256, 832, 3) or wide.dtype != np.uint8
                or not np.array_equal(data["K"], obs["K"])
                or not np.array_equal(data["ids"], obs["ids"][-4:])
                or not np.array_equal(data["times"], obs["times"][-4:])
                or not np.array_equal(wide[:, :, MARGIN:-MARGIN], obs["rgb"][-4:])):
            raise ValueError(f"Wide and driving observations differ for {hist.key}")
    return obs, hist, wide


def _metric_poses(poses, camera):
    """Undo V2 model units for translations only. Positive yaw turns right."""
    scale = float(camera["units_per_metre"])
    out = np.array(poses, dtype=np.float64, copy=True)
    if (not np.isfinite(scale) or scale <= 0 or out.shape != (9, 4, 4)
            or not np.isfinite(out).all() or not np.array_equal(out[0], np.eye(4))):
        raise ValueError("Invalid joint camera poses or translation scale")
    out[:, :3, 3] /= scale
    x, y = np.asarray(camera["xy_m"]).T
    if not np.allclose(out[:, :3, 3], np.column_stack((-y, np.zeros(9), x)), atol=1e-8, rtol=0):
        raise ValueError("Camera translation disagrees with the selected path")
    return out


class Drive:
    """Load once and call predict serially. The stream is reset for each group."""

    def __init__(self, device="cuda"):
        self.encoder = StreamingDepthPro2UVE(device=device, window=4)
        self.driver = SharedDriver(device=device)
        if self.encoder.signature()["weights_sha256"] != self.driver.identity["encoder_weights_sha256"]:
            raise ValueError("Depth encoder and RoadNavDP checkpoint disagree")
        self.calls = 0

    @torch.no_grad()
    def predict(self, source: str, seed: int = 17) -> DriveShot:
        obs, hist, wide = _observed(source)
        K = obs["K"]
        wide_K = K.copy()
        wide_K[0, 2] += MARGIN
        groups, recent, depth, calls = [], [], [], []
        for i, (rgb, when) in enumerate(zip(obs["rgb"], obs["times"], strict=True)):
            if i % 4 == 0:
                self.encoder.reset(hist.key)
            row = self.encoder.step(rgb, float(when), hist.key, float(K[0, 0]))
            self.calls += 1
            calls.append(self.calls)
            feature = row["features"]
            if i >= 12:
                recent.append(feature.permute(1, 2, 0))
                depth.append(row["depth_m"])
            elif i % 4 == 3:
                groups.append(feature.unsqueeze(0))

        # Keep the encoder's channels-last layout for RoadNavDP's spatial pool.
        # The returned history and the fourth driver endpoint share storage.
        features = torch.stack(recent).permute(0, 3, 1, 2)
        anchor = features[-1].unsqueeze(0)
        groups.append(anchor)
        # V2's predict_shared imports its video stack to hash one tensor. Keep
        # the same pointer/digest audit here using only the driving adapter.
        pred = self.driver.predict(groups, hist.times, hist.speeds, seed=seed,
                                   speed_timestamps=hist.speed_times)
        meta = pred.pop("meta")
        digest = hashlib.sha256(anchor.contiguous().cpu().numpy()).hexdigest()
        if (meta["anchor_data_ptr"] != anchor.data_ptr() or meta["anchor_sha256"] != digest
                or meta["feature_shape"] != [1, 384, 16, 28]):
            raise RuntimeError("Driver did not consume the shared cutoff feature")
        pred.update(available=True, key=hist.key, cutoff_frame=hist.ids[-1],
                    history_ids=hist.ids, source_sha256=hist.source_sha256,
                    shared=dict(call=calls[-1], calls=calls, endpoint_calls=calls[3::4],
                                endpoint_ids=hist.ids[3::4], shape=meta["feature_shape"],
                                sha256=digest, same_storage=True, source="Depth Pro 2-S block 12"))
        pred, poses = joint_prediction(pred, obs)
        pred["at"] = time.time()
        return DriveShot(
            history_rgb=obs["rgb"][-4:], history_wide_rgb=wide,
            history_times_s=obs["times"][-4:], history_speed_mps=obs["speeds"][-4:],
            K=K, wide_K=wide_K, history_feature=features, history_depth_m=torch.stack(depth),
            driver=pred, poses_m=_metric_poses(poses, pred["camera"]),
        )
