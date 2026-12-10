"""Bounded CPU tests: old feature recipe, observation boundary and restoration."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import miniworld_live_driver as live


class Encoder(nn.Module):
    embed_dim = 384
    patch_size = 16
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.), requires_grad=False)
        self.calls = []
        self.fail = False
        self.eval()

    def encode(self, x):  # Passing any KV cache is a test failure.
        self.calls.append(x.clone())
        if self.fail:
            raise RuntimeError("encoder failure")
        self.assert_fp32 = x.dtype == torch.float32 and not torch.is_autocast_enabled("cpu")
        feature = F.adaptive_avg_pool2d(x, (12, 16)).repeat(1, 128, 1, 1) * self.weight
        tokens = feature.flatten(2).transpose(1, 2)
        return [tokens + 100, tokens + 200, tokens + 300, tokens], (12, 16)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.batch = None
        self.fail = False

    def sample(self, batch, generator, candidates):
        self.batch = {k: v.clone() for k, v in batch.items()}
        if self.fail:
            raise RuntimeError("head failure")
        delta = torch.rand(1, candidates, 8, 2, generator=generator)
        paths = batch["base"][:, None] + delta + batch["rgb"].mean() * .01
        return paths, torch.tensor([[.3, .9, .4]])


def make():
    depth = SimpleNamespace(encoder=Encoder(), external_kv={"unchanged": 17})
    head = Head()
    with patch.object(live, "_load_driver", return_value=(head, {"global_step": 27460})):
        driver = live.LiveRoadDriver(depth_model=depth, device="cpu")
    return driver, depth, head


def inputs():
    rgb = (torch.arange(4*192*256*3, dtype=torch.int64).reshape(4, 192, 256, 3) % 256).to(torch.uint8)
    return dict(history_rgb=rgb, timestamps=[10., 10.5, 11., 11.5],
                speed_mps=[2., 3., 4., 5.], speed_timestamps=[9.98, 10.48, 10.98, 11.48], seed=217)


class LiveDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_original_per_frame_last_tap_pool_order_and_past_base(self):
        driver, depth, head = make()
        values = inputs(); before = values["history_rgb"].clone()
        rng = torch.get_rng_state().clone(); weight = depth.encoder.weight.clone()
        identity = id(depth.encoder.weight)
        result, timing = driver.predict(**values)
        self.assertIs(driver.depth_model, depth)
        self.assertEqual(len(depth.encoder.calls), 4)
        self.assertTrue(depth.encoder.assert_fp32)
        self.assertEqual(depth.external_kv, {"unchanged": 17})
        reference = []
        for i, frame in enumerate(values["history_rgb"]):
            # Independent implementation of the original disk-cache path:
            # channel-major flattened feature -> RoadWindows reshape/transpose.
            x = frame.clone().permute(2, 0, 1)[None].float()/255
            x = (x-torch.tensor(live.MEAN)[None, :, None, None])/torch.tensor(live.STD)[None, :, None, None]
            self.assertTrue(torch.equal(x, depth.encoder.calls[i]))
            grid = F.adaptive_avg_pool2d(x, (12, 16)).repeat(1, 128, 1, 1) * 2
            flat = F.adaptive_avg_pool2d(grid, (2, 4)).flatten(1)[0].numpy().copy()
            reference.append(torch.from_numpy(flat))
        expected = torch.stack(reference).reshape(4, 384, 8).transpose(1, 2)[None]
        self.assertTrue(torch.equal(head.batch["rgb"], expected))
        self.assertEqual(set(head.batch), {"rgb", "speed", "history_dt", "base"})
        self.assertTrue(torch.equal(head.batch["history_dt"], torch.tensor([[-1.5, -1., -.5, 0.]])))
        self.assertEqual(head.batch["base"][0, :, 0].tolist(), [2.5*i for i in range(1, 9)])
        self.assertEqual(result["selected"], 1)
        self.assertEqual(result["horizon_seconds"], [.5*i for i in range(1, 9)])
        self.assertTrue(result["shared_weights"]); self.assertFalse(result["shared_features"])
        self.assertEqual(torch.tensor(result["trajectories"]).shape, (3, 8, 2))
        self.assertGreaterEqual(timing["driver_encoder_seconds"], 0)
        self.assertGreaterEqual(timing["driver_head_seconds"], 0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(before, values["history_rgb"]))
        self.assertEqual(id(depth.encoder.weight), identity)
        self.assertTrue(torch.equal(weight, depth.encoder.weight))
        again, _ = driver.predict(**values)
        self.assertEqual(result, again)

    def test_reject_bad_history_future_stale_can_and_new_stream_grid_before_encode(self):
        driver, depth, _ = make()
        changes = [dict(timestamps=[10., 10.1, 10.2, 10.3]),
                   dict(timestamps=[10., 10.5, 10.5, 11.5]),
                   dict(timestamps=torch.tensor([10., 10.5, 11., 11.5])),
                   dict(speed_timestamps=[10.01, 10.48, 10.98, 11.48]),
                   dict(speed_timestamps=[9.8, 10.48, 10.98, 11.48]),
                   dict(speed_mps=[2., 3., float("nan"), 5.]),
                   dict(speed_mps=[2., 3., -1., 5.]), dict(seed=True),
                   dict(history_rgb=torch.zeros(4, 256, 448, 3, dtype=torch.uint8)),
                   dict(history_rgb=torch.zeros(4, 192, 256, 3))]
        for change in changes:
            with self.subTest(change=tuple(change)):
                with self.assertRaises(ValueError): driver.predict(**(inputs() | change))
        self.assertEqual(depth.encoder.calls, [])
        with self.assertRaises(TypeError):
            driver.predict(**inputs(), target_xy=torch.zeros(8, 2))

    def test_precision_autocast_restored_and_lock_released_on_both_failures(self):
        driver, depth, head = make()
        original = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
        try:
            torch.set_float32_matmul_precision("medium")
            torch.backends.cudnn.allow_tf32 = True
            for module in (depth.encoder, head):
                module.fail = True
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    with self.assertRaises(RuntimeError): driver.predict(**inputs())
                    self.assertTrue(torch.is_autocast_enabled("cpu"))
                self.assertEqual(torch.get_float32_matmul_precision(), "medium")
                self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
                self.assertTrue(torch.backends.cudnn.allow_tf32)
                self.assertFalse(driver._busy.locked())
                module.fail = False
            driver.predict(**inputs())
        finally:
            torch.set_float32_matmul_precision(original[0])
            torch.backends.cudnn.allow_tf32 = original[1]

    def test_unfrozen_wrong_device_or_training_encoder_rejected_without_mutation(self):
        for mode in ("training", "gradient", "dtype", "wrong_device"):
            depth = SimpleNamespace(encoder=Encoder())
            if mode == "training": depth.encoder.train()
            if mode == "gradient": depth.encoder.weight.requires_grad_(True)
            if mode == "dtype": depth.encoder.to(torch.bfloat16)
            with self.subTest(mode=mode), patch.object(live, "_load_driver") as loader:
                with self.assertRaises(ValueError):
                    live.LiveRoadDriver(depth_model=depth, device="cuda" if mode == "wrong_device" else "cpu")
                loader.assert_not_called()

    def test_serial_reentrancy_guard(self):
        driver, depth, _ = make()
        driver._busy.acquire()
        try:
            with self.assertRaises(RuntimeError): driver.predict(**inputs())
            self.assertEqual(depth.encoder.calls, [])
        finally: driver._busy.release()


if __name__ == "__main__":
    unittest.main()
