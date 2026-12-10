"""Drive the frozen RoadNavDP with four observations of the shared V2 feature."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# The Spark installation keeps the exact driver scheduler in this venv.
sys.path.append(str(ROOT / ".venvs/navdp/lib/python3.12/site-packages"))
from scripts.miniworld_live_driver import (
    CHECKPOINT_SHA256, ENCODER_SHA256, FRAME, _load_driver, digest, original_math,
)

CALIBRATION = ROOT / "V2/training/driver/calibration.pt"
CONTRACT = "v2-shared-384x16x28-to-road-8x384-affine-v1"


def pool_feature(feature):
    """Spatial row-major 2×4 tiles, with 384 channels per tile."""
    if tuple(feature.shape) != (1, 384, 16, 28) or not torch.is_floating_point(feature):
        raise ValueError("Expected a floating point shared feature [1,384,16,28]")
    return F.adaptive_avg_pool2d(feature.float(), (2, 4)).flatten(2).transpose(1, 2)


class SharedDriver:
    def __init__(self, device="cuda", calibration=CALIBRATION):
        self.device = torch.device(device)
        state = torch.load(calibration, map_location="cpu", weights_only=True)
        if (state["contract"] != CONTRACT or state["encoder_sha256"] != ENCODER_SHA256
                or state["driver_sha256"] != CHECKPOINT_SHA256):
            raise ValueError("Shared-driver calibration belongs to a different model")
        for name in ("scale", "bias"):
            value = state[name]
            if value.shape != (8, 384) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid calibration tensor {name}")
            setattr(self, name, value.to(self.device, dtype=torch.float32))
        self.calibration_sha256 = digest(calibration)
        self.model, self.identity = _load_driver(ROOT / "V1/weights/driver/last.pt", self.device)

    @torch.inference_mode()
    def predict(self, features, times, speeds, seed=17, *, speed_timestamps=None):
        """Receive observed feature objects in chronological order; never encode RGB."""
        if len(features) != 4:
            raise ValueError("Driver requires four actual observations")
        t = torch.as_tensor(times, dtype=torch.float64, device="cpu")
        s = torch.as_tensor(speeds, dtype=torch.float64, device="cpu")
        if (t.shape != (4,) or s.shape != (4,) or not torch.isfinite(t).all()
                or not torch.isfinite(s).all() or (s < 0).any()):
            raise ValueError("Four finite timestamps and nonnegative CAN speeds required")
        if ((t.diff() < .45 - 1e-7) | (t.diff() > .55 + 1e-7)).any():
            raise ValueError("Driver feature observations must be 0.45..0.55 seconds apart")
        if speed_timestamps is not None:
            can = torch.as_tensor(speed_timestamps, dtype=torch.float64, device="cpu")
            if (can.shape != (4,) or not torch.isfinite(can).all() or (can.diff() < 0).any()
                    or ((t - can < 0) | (t - can > .1 + 1e-7)).any()):
                raise ValueError("CAN measurements must be observed by each frame and <=0.1 s old")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("Expected an integer random seed in [0,2**63)")
        anchor = features[-1]
        meta = {"anchor_data_ptr": anchor.data_ptr(), "feature_shape": list(anchor.shape),
                "anchor_sha256": hashlib.sha256(
                    anchor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
                ).hexdigest()}
        with original_math(), torch.autocast(self.device.type, enabled=False):
            pooled = torch.stack([pool_feature(feature) for feature in features], dim=1).to(self.device)
            rgb = pooled * self.scale + self.bias
            if not torch.isfinite(rgb).all():
                raise ValueError("Nonfinite shared driver features")
            speed = s.to(self.device, torch.float32)[None]
            dt = (t - t[-1]).to(self.device, torch.float32)[None]
            future = torch.arange(1, 9, device=self.device, dtype=torch.float32) * .5
            base = torch.stack((speed[0, -1] * future, torch.zeros_like(future)), -1)[None]
            generator = torch.Generator(device=self.device).manual_seed(seed)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                paths, scores = self.model.sample(
                    {"rgb": rgb, "speed": speed, "history_dt": dt, "base": base}, generator, candidates=3)
        if (paths.shape != (1, 3, 8, 2) or scores.shape != (1, 3)
                or not torch.isfinite(paths).all() or not torch.isfinite(scores).all()):
            raise RuntimeError("Invalid RoadNavDP predictions")
        return {"trajectories": paths[0].float().cpu().tolist(), "scores": scores[0].float().cpu().tolist(),
                "selected": int(scores[0].argmax()), "frame": FRAME, "horizon_seconds": future.tolist(),
                "history_timestamp_s": t.tolist(), "history_speed_mps": s.tolist(),
                "speed_timestamp_s": can.tolist() if speed_timestamps is not None else None,
                "seed": seed, "meta": meta, "calibration_sha256": self.calibration_sha256,
                "feature_contract": CONTRACT, **self.identity}
