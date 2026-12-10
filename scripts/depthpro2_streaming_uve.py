"""Frozen, causal Depth Pro 2-S features and metric depth from one encoder pass.

One instance is one camera stream. Do not share its state between cameras or
call it concurrently. Scene changes and discontinuities start a fresh cache.
Inputs must already be rectified and resized, with focal_px in those pixels.
The caller must not provide real frames after the prediction's observation
cutoff when preparing world-model conditioning.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "Depth Pro 2/code/src"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_upstream(model_dir):
    # Lazy import keeps the pure state/causality tests independent of timm/hub.
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from depth_pro_2 import DepthPro2
    from depth_pro_2.network.encoder import KVCache
    model = DepthPro2.from_pretrained(
        str(model_dir), strict=True, local_files_only=True, precision=torch.float32)
    return model, KVCache


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


@contextmanager
def _full_precision(device):
    # Existing runners also disable TF32. Restore their setting after this call.
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = old_matmul
            torch.backends.cudnn.allow_tf32 = old_cudnn


class StreamingDepthPro2UVE:
    """One frozen S model and one independent upstream unbuffered KV cache.

    step() returns features [384,H/16,W/16] and optical-axis depth [H,W],
    both FP32 on device. A zero inverse depth produces +inf, as upstream does;
    depth_valid excludes those pixels. No clipping or metric accuracy claim is
    implied. A cache contains at most window frames' keys, current included;
    deeper cached representations may carry information from earlier history.
    """

    def __init__(self, model_dir=None, device="cuda", window=4, max_gap_s=0.2):
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError("window must be a positive integer")
        if not math.isfinite(float(max_gap_s)) or max_gap_s <= 0:
            raise ValueError("max_gap_s must be finite and positive")
        self.device = torch.device(device)
        self.window = window
        self.max_gap_s = float(max_gap_s)
        self.model_dir = Path(model_dir or ROOT / "Depth Pro 2/models/DepthPro2-S")
        self.model, self._cache_factory = _load_upstream(self.model_dir)
        self.model = self.model.to(device=self.device, dtype=torch.float32).eval()
        self.model.requires_grad_(False)
        if self.model.encoder.embed_dim != 384 or self.model.encoder.patch_size != 16:
            raise ValueError("This feature contract requires Depth Pro 2-S / patch16 / 384 channels")
        self.model.precision = torch.float32
        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self._scene_id = None
        self._timestamp_s = None
        self._image_hw = None
        self._focal_px = None
        self._cache = self._cache_factory(window)
        self._pending_reset = "initial"
        self._hashes = None

    @staticmethod
    def _check_scene(scene_id):
        if not isinstance(scene_id, str) or not scene_id.strip():
            raise ValueError("scene_id must be a nonempty string")

    def reset(self, scene_id):
        """Explicitly forget this camera's history, including its prior timestamp."""
        self._check_scene(scene_id)
        self._clear(scene_id, "manual_reset")

    def _clear(self, scene_id, reason):
        self._cache = self._cache_factory(self.window)
        self._scene_id = scene_id
        self._timestamp_s = None
        self._image_hw = None
        self._focal_px = None
        self._pending_reset = reason

    @torch.no_grad()
    def step(self, rgb, timestamp_s, scene_id, focal_px):
        """Consume exactly one observed uint8 HWC RGB image in timestamp order.

        Scene, gap, size or focal changes reset automatically and are reported.
        Nonmonotonic timestamps within a scene are rejected, without advancing
        the state. For camera changes, create a separate instance or reset it.
        """
        self._check_scene(scene_id)
        timestamp_s, focal_px = float(timestamp_s), float(focal_px)
        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")
        if not math.isfinite(focal_px) or focal_px <= 0:
            raise ValueError("focal_px must be finite, positive and explicitly calibrated")
        rgb = torch.as_tensor(rgb)
        if rgb.dtype != torch.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("Expected one uint8 RGB image [H,W,3]")
        height, width = rgb.shape[:2]
        if min(height, width) < 32 or height % 32 or width % 32:
            raise ValueError("H and W must be nonempty multiples of 32")
        image_hw = (height, width)
        same_scene = scene_id == self._scene_id
        if same_scene and self._timestamp_s is not None and timestamp_s <= self._timestamp_s:
            raise ValueError("Nonmonotonic timestamp: frames within a scene must arrive strictly in order")

        if self._scene_id is None:
            self._scene_id = scene_id
        elif not same_scene:
            self._clear(scene_id, "scene_change")
        elif self._timestamp_s is not None:
            # Tiny tolerance prevents a nominal gap exactly at the limit from
            # being reset solely by floating point subtraction of timestamps.
            if timestamp_s - self._timestamp_s > self.max_gap_s + 1e-7:
                self._clear(scene_id, "time_gap")
            elif image_hw != self._image_hw:
                self._clear(scene_id, "image_size_change")
            elif not math.isclose(focal_px, self._focal_px, rel_tol=1e-7, abs_tol=1e-7):
                self._clear(scene_id, "focal_length_change")

        reset_reason = self._pending_reset
        x = rgb.to(device=self.device).permute(2, 0, 1)[None].float() / 255.0
        x = (x - self._mean) / self._std
        try:
            with _full_precision(self.device):
                # encode advances the stream exactly once. Reuse all taps for
                # depth; do not call model.forward/infer/stream.step afterwards.
                taps, grid = self.model.encoder.encode(x, self._cache)
                if len(taps) != 4 or tuple(grid) != (height // 16, width // 16):
                    raise RuntimeError("Unexpected upstream four-tap spatial contract")
                features = taps[-1].transpose(1, 2).reshape(384, *grid).float().clone()
                inverse = self.model.decode_frame(taps, grid).float()
                if inverse.shape != (1, 1, height, width):
                    raise RuntimeError("Unexpected upstream depth shape")
                if not torch.isfinite(features).all() or not torch.isfinite(inverse).all() or (inverse < 0).any():
                    raise RuntimeError("Nonfinite features or invalid inverse depth")
                depth = (focal_px / (width * inverse[0, 0])).clone()
        except Exception:
            # encode mutates its cache before decode finishes; never reuse a
            # partially advanced cache after an inference failure.
            self._clear(scene_id, "inference_error")
            raise
        self._timestamp_s, self._image_hw, self._focal_px = timestamp_s, image_hw, focal_px
        self._pending_reset = None
        return {"features": features, "depth_m": depth, "depth_valid": torch.isfinite(depth) & (depth > 0),
                "timestamp_s": timestamp_s, "scene_id": scene_id, "focal_px": focal_px,
                "image_hw": image_hw, "reset_reason": reset_reason}

    def signature(self):
        """Identity for caches; deliberately distinct from independent-frame UVE."""
        if self._hashes is None:
            self._hashes = {
                "weights_sha256": _digest(self.model_dir / "model.safetensors"),
                "config_sha256": _digest(self.model_dir / "config.json"),
                "implementation_sha256": _digest(__file__),
                "upstream_sha256": {name: _digest(UPSTREAM / "depth_pro_2" / name)
                                    for name in ("model.py", "streaming.py", "network/encoder.py", "network/decoder.py")}}
        return {"contract": "depthpro2-s-unbuffered-fp32-native-patch16-v1",
                "name": "Depth Pro 2-S", "frozen": True, "window": self.window,
                "max_gap_s": self.max_gap_s, "compute_precision": "fp32; autocast and TF32 disabled",
                "input": "rectified resized uint8 RGB HWC, H/W multiples of 32",
                "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
                "features": "last of four reassembled-block taps; prefixes removed; [384,H/16,W/16]; no pooling",
                "depth": "optical-axis metres; focal_px/(input_width*inverse_depth); infinity retained",
                "focal": "required calibrated fx in input-image pixels; no FOV estimation",
                "temporal_mode": "upstream unbuffered KV; current and observed history only; one state per camera",
                "reset_policy": "new scene, gap, size/focal change, explicit reset, or inference failure",
                "timestamp_policy": "strictly increasing within a scene; no future input",
                **self._hashes}
