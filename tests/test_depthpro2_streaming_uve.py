"""State/causality tests with a tiny CPU stub; optional real-image CUDA parity.

python tests/test_depthpro2_streaming_uve.py
python tests/test_depthpro2_streaming_uve.py --real-cuda --output runs/EXPERIMENT/streaming-check.json
The stub is a contract test only. Real CUDA parity checks numerical equivalence,
not metric-depth accuracy, future-prediction quality or driving performance.
"""
import argparse
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import depthpro2_streaming_uve as streaming


class StubCache:
    def __init__(self, window):
        self.window = window
        self.frames = []


class StubEncoder(nn.Module):
    embed_dim, patch_size = 384, 16

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.calls = 0

    def encode(self, x, cache):
        self.calls += 1
        current = F.avg_pool2d(x.mean(1, keepdim=True), 16) * self.scale
        cache.frames.append(current)
        cache.frames = cache.frames[-cache.window:]
        feature = torch.stack(cache.frames).mean(0).flatten(2).transpose(1, 2).expand(-1, -1, 384)
        # Four different taps make accidentally decoding only the last tap fail.
        return [feature + i for i in range(4)], tuple(current.shape[-2:])


class StubModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = StubEncoder()
        self.decode_calls = 0
        self.fail_decode = False
        self.zero_depth = False

    def decode_frame(self, taps, grid):
        self.decode_calls += 1
        if self.fail_decode:
            self.fail_decode = False
            raise RuntimeError("test decoder failure")
        if self.zero_depth:
            return taps[0].new_zeros(1, 1, grid[0] * 16, grid[1] * 16)
        value = torch.stack([t.mean(-1) for t in taps]).mean(0).reshape(1, 1, *grid).abs() + 1
        return F.interpolate(value, scale_factor=16, mode="nearest")


class StateContracts(unittest.TestCase):
    def setUp(self):
        loader = patch.object(streaming, "_load_upstream", side_effect=lambda _: (StubModel(), StubCache))
        loader.start()
        self.addCleanup(loader.stop)
        self.rgb = torch.full((32, 64, 3), 40, dtype=torch.uint8)

    def new(self, **kwargs):
        return streaming.StreamingDepthPro2UVE(device="cpu", **kwargs)

    def test_one_encode_shared_decode_and_metric_scale(self):
        model = self.new()
        out = model.step(self.rgb, 0, "a", 80)
        self.assertEqual(model.model.encoder.calls, 1)
        self.assertEqual(model.model.decode_calls, 1)
        self.assertEqual(out["features"].shape, (384, 2, 4))
        self.assertEqual(out["depth_m"].shape, (32, 64))
        self.assertEqual(out["features"].dtype, torch.float32)
        self.assertFalse(out["features"].requires_grad)
        self.assertTrue(all(not p.requires_grad for p in model.model.parameters()))
        # Recompute the stub's deliberately four-tap inverse-depth definition.
        last = out["features"].mean(0)
        inverse = (last - 1.5).abs() + 1
        expected = 80 / (64 * inverse.repeat_interleave(16, 0).repeat_interleave(16, 1))
        torch.testing.assert_close(out["depth_m"], expected)
        fresh = self.new().step(self.rgb, 0, "a", 160)
        torch.testing.assert_close(fresh["depth_m"], out["depth_m"] * 2)

    def test_future_prefix_and_separate_stream_isolation(self):
        left, right = self.new(), self.new()
        a0 = left.step(self.rgb, 0, "a", 80)
        b0 = right.step(self.rgb, 0, "a", 80)
        snapshot = a0["features"].clone()
        a1 = left.step(self.rgb + 30, .1, "a", 80)
        b1 = right.step(self.rgb + 30, .1, "a", 80)
        left.step(self.rgb + 100, .2, "a", 80)
        right.step(self.rgb + 2, .2, "a", 80)
        torch.testing.assert_close(a0["features"], b0["features"], rtol=0, atol=0)
        torch.testing.assert_close(a0["features"], snapshot, rtol=0, atol=0)
        torch.testing.assert_close(a1["features"], b1["features"], rtol=0, atol=0)
        self.assertIsNot(left._cache, right._cache)
        self.assertFalse(torch.equal(a1["features"], self.new().step(self.rgb + 30, .1, "a", 80)["features"]))

    def test_resets_are_fresh_and_gap_at_limit_keeps_history(self):
        model = self.new(max_gap_s=.2)
        self.assertEqual(model.step(self.rgb, 1, "a", 80)["reset_reason"], "initial")
        self.assertIsNone(model.step(self.rgb + 5, 1.2, "a", 80)["reset_reason"])
        for timestamp, scene, reason in [(1.5, "a", "time_gap"), (0, "b", "scene_change")]:
            result = model.step(self.rgb + 20, timestamp, scene, 80)
            fresh = self.new().step(self.rgb + 20, timestamp, scene, 80)
            self.assertEqual(result["reset_reason"], reason)
            torch.testing.assert_close(result["features"], fresh["features"], rtol=0, atol=0)
        model.reset("b")
        self.assertEqual(model.step(self.rgb, 0, "b", 80)["reset_reason"], "manual_reset")
        wide = torch.full((64, 64, 3), 40, dtype=torch.uint8)
        self.assertEqual(model.step(wide, .1, "b", 80)["reset_reason"], "image_size_change")
        self.assertEqual(model.step(wide, .2, "b", 100)["reset_reason"], "focal_length_change")

    def test_invalid_input_and_reversed_time_do_not_advance(self):
        model = self.new()
        model.step(self.rgb, 1, "a", 80)
        original_cache = model._cache
        for rgb, timestamp, scene, focal in [
                (self.rgb, 1, "a", 80), (self.rgb, .5, "a", 80),
                (self.rgb, float("nan"), "a", 80), (self.rgb, 1.1, "a", 0),
                (self.rgb.float(), 1.1, "a", 80), (self.rgb[:31], 1.1, "a", 80),
                (self.rgb, 1.1, "", 80), (self.rgb, 1.1, "a", float("inf"))]:
            with self.subTest(timestamp=timestamp, focal=focal, shape=rgb.shape):
                with self.assertRaises(ValueError):
                    model.step(rgb, timestamp, scene, focal)
                self.assertEqual(model.model.encoder.calls, 1)
                self.assertIs(model._cache, original_cache)
        model.step(self.rgb + 10, 1.1, "a", 80)
        self.assertEqual(model.model.encoder.calls, 2)

    def test_failed_decode_discards_partial_cache_and_infinity_is_valid(self):
        model = self.new()
        model.step(self.rgb, 0, "a", 80)
        model.model.fail_decode = True
        with self.assertRaisesRegex(RuntimeError, "test decoder failure"):
            model.step(self.rgb + 20, .1, "a", 80)
        recovered = model.step(self.rgb + 20, .1, "a", 80)
        self.assertEqual(recovered["reset_reason"], "inference_error")
        fresh = self.new().step(self.rgb + 20, .1, "a", 80)
        torch.testing.assert_close(recovered["features"], fresh["features"], rtol=0, atol=0)
        model.model.zero_depth = True
        infinite = model.step(self.rgb, .2, "a", 80)
        self.assertTrue(torch.isinf(infinite["depth_m"]).all())
        self.assertFalse(infinite["depth_valid"].any())


def real_cuda_check():
    """Real RGB + official weights; parity and state checks, no training."""
    import numpy as np
    from PIL import Image
    if not torch.cuda.is_available():
        raise RuntimeError("--real-cuda requires CUDA; no silent CPU substitute")
    torch.manual_seed(17)
    files = sorted((ROOT / "samples/surround").glob("*.jpg"))[:3]
    if len(files) < 3:
        raise RuntimeError("Three bundled RGB images are required")
    rgb = [torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((448, 256)))) for p in files]
    model = streaming.StreamingDepthPro2UVE(window=4)
    # Distinct sample images are numerical fixtures, not a real temporal scene;
    # fx=448 is a fixture, not a metric accuracy claim about their calibration.
    reference_stream = model.model.stream(mode="unbuffered", window=4, f_px=448.)
    reference_cache = model._cache_factory(4)
    feature_errors, depth_errors, elapsed = [], [], []
    with torch.no_grad(), streaming._full_precision(torch.device("cuda")):
        first = None
        for index, frame in enumerate(rgb):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            actual = model.step(frame, index * .1, "numerical-fixture", 448.)
            end.record(); end.synchronize()
            elapsed.append(begin.elapsed_time(end))
            x = frame.cuda().permute(2, 0, 1)[None].float() / 255
            x = (x - model._mean) / model._std
            taps, grid = model.model.encoder.encode(x, reference_cache)
            expected_feature = taps[-1].transpose(1, 2).reshape(384, *grid)
            expected_depth = reference_stream.step(x[0])[0]["depth"]
            torch.testing.assert_close(actual["features"], expected_feature, rtol=0, atol=0)
            torch.testing.assert_close(actual["depth_m"], expected_depth, rtol=2e-5, atol=2e-5)
            feature_errors.append((actual["features"] - expected_feature).abs().max().item())
            valid = torch.isfinite(expected_depth) & torch.isfinite(actual["depth_m"])
            depth_errors.append((actual["depth_m"][valid] - expected_depth[valid]).abs().max().item())
            if first is None:
                first = actual["features"].clone()
        model.reset("numerical-fixture")
        reset = model.step(rgb[0], 0, "numerical-fixture", 448.)
        torch.testing.assert_close(reset["features"], first, rtol=0, atol=0)
    return {"passed": True, "scope": "real-image numerical parity only; images are not a temporal dataset and fx is a fixture",
            "inputs": [str(p.relative_to(ROOT)) for p in files], "image_hw": [256, 448],
            "feature_max_abs": feature_errors, "depth_max_abs_m": depth_errors,
            "step_ms": elapsed, "timing_scope": "one call including H2D; first includes startup; not throughput or real-time claim",
            "device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "signature": model.signature()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-cuda", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(StateContracts))
    report = {"cpu_stub": {"passed": result.wasSuccessful(), "tests": result.testsRun,
                           "scope": "state and numerical contract only; no depth/driving accuracy"}}
    if result.wasSuccessful() and args.real_cuda:
        report["real_cuda"] = real_cuda_check()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)
