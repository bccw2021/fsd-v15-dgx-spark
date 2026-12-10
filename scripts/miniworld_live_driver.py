"""Live RoadNavDP adapter retaining its original independent-frame input recipe.

The caller may lend StreamingDepthPro2UVE.model, but must serialize this call
with that stream's step(). We reuse weights, never its KV cache or features.
Frames must come from one continuous camera/scene, selected at 0.5 s intervals
and PIL BILINEAR resized to 192x256, as in prepare_comma_pilot.py. The caller
must flush its history on discontinuities; this array-only API cannot infer a
scene identity. This is inference composition, not a jointly trained model.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHECKPOINT = ROOT / "runs/depthpro2-uve-20261203/road-navdp/last.pt"
CHECKPOINT_SHA256 = "e4283a602ef9973c9c48c7450a96a1c5a65e9e1836e2c82ca352377e52d1d22b"
ENCODER_SHA256 = "583c4d630779fd231f969c738733624963ad34bd3c29f9c64088257e3436f97c"
MANIFEST_SHA256 = "d89cdaa329e64db37aa9041a3de09a6624fcc40fec14b794fdd36838f8827738"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FEATURE_CONTRACT = "DepthPro2-S-fp32-192x256-pool2x4-independent-v1"
COMPATIBILITY = "原训练输入规格：192×256、4帧约0.5秒间隔、每帧独立FP32编码；同权重但不共享流式特征，未联合训练"
FRAME = "current camera/device origin; x forward, y left; meters (not vehicle center)"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def original_math():
    """Restore the worker's matmul/TF32 settings, including after an exception."""
    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def _load_driver(checkpoint, device):
    checkpoint = Path(checkpoint)
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Only the independently verified RoadNavDP last.pt is supported")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (state["global_step"] != 27460 or state["settings"]["model"] != {"decoder_layers": 8}
            or state["data_manifest_sha256"] != MANIFEST_SHA256
            or state["data_identity"]["weights_sha256"] != ENCODER_SHA256):
        raise ValueError("Road checkpoint configuration/encoder identity mismatch")
    for name, expected in state["settings"]["source_sha256"].items():
        if Path(name).name != name or digest(ROOT / "scripts" / name) != expected:
            raise ValueError("Original driver source changed: " + name)
    from scripts.navdp_depthpro2_road import RoadNavDP
    # Initialization is immediately overwritten; do not consume worker RNG.
    with torch.random.fork_rng(devices=[]):
        driver = RoadNavDP(**state["settings"]["model"])
    driver.load_state_dict(state["model"], strict=True)
    driver.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    return driver, {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": CHECKPOINT_SHA256,
                    "global_step": state["global_step"], "encoder_weights_sha256": ENCODER_SHA256}


def _vector(value, name, timestamps=False):
    value = torch.as_tensor(value)
    if timestamps and value.dtype != torch.float64:
        # Python lists retain double precision when explicitly constructed here.
        raise ValueError(name + " must retain float64 timestamps (or use Python lists)")
    value = value.detach().to(device="cpu", dtype=torch.float64).clone()
    if tuple(value.shape) != (4,) or not torch.isfinite(value).all():
        raise ValueError(name + " requires four finite values")
    return value


def validate_observations(history_rgb, timestamps, speed_mps, speed_timestamps, seed):
    rgb = torch.as_tensor(history_rgb)
    if rgb.dtype != torch.uint8 or tuple(rgb.shape) != (4, 192, 256, 3):
        raise ValueError("Expected uint8 RGB [4,192,256,3]; no implicit resize or history padding")
    def stamps(value, name):
        if isinstance(value, (list, tuple)):
            value = torch.tensor(value, dtype=torch.float64)
        return _vector(value, name, timestamps=True)
    times = stamps(timestamps, "timestamps")
    can_times = stamps(speed_timestamps, "speed_timestamps")
    speed = _vector(speed_mps, "speed_mps")
    gaps = torch.diff(times)
    if ((gaps < .45 - 1e-7) | (gaps > .55 + 1e-7)).any():
        raise ValueError("Original driver requires 0.45..0.55 s historical frame gaps")
    ages = times - can_times
    if (ages < 0).any() or (ages > .1 + 1e-7).any():
        raise ValueError("CAN speed must be observed by each frame and at most 0.1 s old")
    if (torch.diff(can_times) < 0).any() or (speed < 0).any():
        raise ValueError("CAN timestamps must be monotone and speeds nonnegative")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")
    return rgb, times, speed, can_times


class LiveRoadDriver:
    def __init__(self, *, depth_model, device="cuda", checkpoint=CHECKPOINT):
        self.device = torch.device(device)
        self.depth_model = depth_model  # Preserve the caller's actual object.
        self.encoder = depth_model.encoder
        if self.encoder.embed_dim != 384 or self.encoder.patch_size != 16:
            raise ValueError("Requires the original DepthPro2-S / patch16 encoder")
        parameters = tuple(self.encoder.parameters())
        if (self.device.type == "cuda" and self.device.index is None and parameters
                and parameters[0].device.type == "cuda"):
            self.device = parameters[0].device
        if (not parameters or any(m.training for m in self.encoder.modules())
                or any(p.requires_grad or p.dtype != torch.float32 or p.device != self.device
                       for p in parameters)):
            raise ValueError("Lent encoder must already be frozen, eval, FP32, and on the requested device")
        self.model, self.identity = _load_driver(checkpoint, self.device)
        self.mean = torch.tensor(MEAN, device=self.device)[None, :, None, None]
        self.std = torch.tensor(STD, device=self.device)[None, :, None, None]
        self._busy = threading.Lock()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def predict(self, history_rgb, timestamps, speed_mps, speed_timestamps, seed):
        rgb, times, speeds, can_times = validate_observations(
            history_rgb, timestamps, speed_mps, speed_timestamps, seed)
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("LiveRoadDriver must be called serially")
        try:
            with original_math():
                self._sync(); started = time.perf_counter()
                feature_rows = []
                with torch.autocast(self.device.type, enabled=False):
                    # Preserve the original preparation's per-frame invocation,
                    # floating-point operation order, last tap and flatten order.
                    for frame in rgb:
                        x = frame.clone().permute(2, 0, 1)[None].to(self.device).float() / 255
                        taps, grid = self.encoder.encode((x - self.mean) / self.std)
                        if len(taps) != 4 or tuple(grid) != (12, 16) or tuple(taps[-1].shape) != (1, 192, 384):
                            raise RuntimeError("Unexpected original encoder tap/grid shape")
                        pooled = F.adaptive_avg_pool2d(
                            taps[-1].transpose(1, 2).reshape(1, -1, *grid), (2, 4)).flatten(1)
                        if pooled.dtype != torch.float32 or not torch.isfinite(pooled).all():
                            raise RuntimeError("Nonfinite or non-FP32 independent driver features")
                        feature_rows.append(pooled[0])
                    features = torch.stack(feature_rows).reshape(4, 384, 8).transpose(1, 2)[None]
                self._sync(); encoded = time.perf_counter()
                speed = speeds.to(device=self.device, dtype=torch.float32)[None]
                dt = (times-times[-1]).to(device=self.device, dtype=torch.float32)[None]
                nominal = torch.arange(1, 9, device=self.device, dtype=torch.float32) * .5
                base = torch.stack((speed[0, -1] * nominal, torch.zeros_like(nominal)), -1)[None]
                batch = {"rgb": features, "speed": speed, "history_dt": dt, "base": base}
                generator = torch.Generator(device=self.device).manual_seed(seed)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    paths, scores = self.model.sample(batch, generator, candidates=3)
                if tuple(paths.shape) != (1, 3, 8, 2) or tuple(scores.shape) != (1, 3):
                    raise RuntimeError("Unexpected RoadNavDP output shape")
                if not torch.isfinite(paths).all() or not torch.isfinite(scores).all():
                    raise RuntimeError("Nonfinite RoadNavDP predictions")
                self._sync(); finished = time.perf_counter()
            driver = {"status": "ready", "trajectories": paths[0].float().cpu().tolist(),
                      "scores": scores[0].float().cpu().tolist(), "selected": int(scores[0].argmax()),
                      "frame": FRAME, "horizon_seconds": [i*.5 for i in range(1, 9)],
                      "shared_weights": True, "shared_features": False, "compatibility": COMPATIBILITY,
                      "feature_contract": FEATURE_CONTRACT, "history_timestamp_s": times.tolist(),
                      "speed_timestamp_s": can_times.tolist(), "history_speed_mps": speeds.tolist(),
                      "navigation": "unknown", "score_semantics": "demonstration matching, not collision safety",
                      "seed": seed, **self.identity}
            timing = {"driver_encoder_seconds": encoded-started, "driver_head_seconds": finished-encoded,
                      "driver_total_seconds": finished-started,
                      "includes": "4 independent encodes, feature pooling, 10-step 3-candidate head, synchronized GPU work",
                      "excludes": "model loading, image reading/resizing, output CPU conversion and JSON serialization"}
            return driver, timing
        finally:
            self._busy.release()


def metadata(checkpoint=CHECKPOINT):
    """No model construction, image reads, or CUDA initialization."""
    checkpoint = Path(checkpoint)
    actual = digest(checkpoint)
    if actual != CHECKPOINT_SHA256:
        raise ValueError("Verified driver checkpoint identity mismatch")
    return {"schema": "miniworld-live-road-driver-v1", "status": "metadata_ready",
            "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": actual,
            "encoder_weights_sha256_expected": ENCODER_SHA256,
            "feature_contract": FEATURE_CONTRACT, "shared_weights": True, "shared_features": False,
            "compatibility": COMPATIBILITY, "source_sha256": digest(__file__),
            "cuda_initialized": torch.cuda.is_initialized(), "gpu_inference_tested": False,
            "caller_obligations": ["Lend the original verified frozen DepthPro2-S model",
                "Serialize stream.step and driver.predict on the shared model",
                "Select four same-scene historical frames at about 0.5 s; flush on discontinuity",
                "PIL BILINEAR resize to width256,height192; RGB uint8; latest-past CAN <=0.1s old"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true", required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    print(json.dumps(metadata(args.checkpoint), ensure_ascii=False, indent=2))
