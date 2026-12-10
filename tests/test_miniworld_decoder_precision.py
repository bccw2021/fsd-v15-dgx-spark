"""CPU parameter, normalization and pre-clamp failure checks; no real GPU VAE."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]

import numpy as np
import torch
from miniworld.vae.wan22_vae import RMS_norm
import benchmark_miniworld_decoder_precision as precision


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2 = torch.nn.Conv2d(2, 3, 3)
        self.conv3 = torch.nn.Conv3d(2, 3, 3)
        self.norm = RMS_norm(2, images=False)
        self.other = torch.nn.Linear(2, 3)
        self.register_buffer("normalization_buffer", torch.full((2,), .1234567))
        for parameter in self.parameters():
            parameter.data.fill_(.1234567)


class ToyVAE:
    def __init__(self, *, vae_pth, dtype, device):
        self.model = ToyModel().to(device)
        self.dtype = dtype
        self.scale = [torch.tensor([.1234567, .9876543], dtype=dtype, device=device),
            torch.tensor([1.234567, 2.345678], dtype=dtype, device=device)]


class StreamingDouble:
    def __init__(self, vae):
        self.vae = vae

    def begin(self):
        self.vae.decode_stream_begin()

    def step(self, latent):
        return self.vae.decode_stream_step(latent)

    def end(self):
        self.vae.decode_stream_end()


class DecodeDouble:
    def __init__(self, invalid=None, error_on_second=False):
        self.dtype = torch.bfloat16
        self.model = self
        self.invalid = invalid
        self.error_on_second = error_on_second
        self.begins = self.ends = 0
        self.chunks = []

    def decode_stream_begin(self):
        self.begins += 1
        self.index = 0

    def decode_stream_step(self, latent):
        self.chunks.append(latent.shape[2])
        if self.error_on_second and self.index:
            raise RuntimeError("decoder failed")
        frames = 4 * latent.shape[2] - (3 if self.index == 0 else 0)
        out = torch.zeros(1, 3, frames, 2, 3)
        if self.invalid is not None and self.index == 0:
            out[0, 0, 0, 0, 0] = self.invalid
        self.index += latent.shape[2]
        return out

    def decode_stream_end(self):
        self.ends += 1
        self.index = 0


def decode(vae, latent=None):
    if latent is None:
        latent = torch.zeros(1, 48, 3, 2, 3)
    return precision.timed_decode_checked(vae, latent, synchronize=lambda: None, decoder_factory=StreamingDouble)


def metadata_fixture():
    rows = [{"sample_id": f"r{route}-{index}", "route": f"route{route}", "eval_partition": "dev"}
        for route in range(4) for index in range(4)]
    rows.append({"sample_id": "sealed", "route": "test-route", "eval_partition": "test"})
    samples = [{"sample_id": f"r{route}-0", "route": f"route{route}", "partition": "dev"} for route in range(4)]
    return {"samples": rows}, {"plan": {"samples": samples}}


class DecoderPrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_every_arm_gets_a_fresh_fp32_constructor_and_exact_fp32_scale(self):
        calls, instances, signatures = [], [], []
        def factory(**kwargs):
            calls.append(kwargs.copy()); value = ToyVAE(**kwargs); instances.append(value); return value
        for case in precision.CASES:
            vae, signature = precision.fresh_vae(factory, case, torch.device("cpu"))
            signatures.append(signature)
            self.assertEqual(vae.dtype, torch.bfloat16)
            self.assertTrue(all(value.dtype == torch.float32 for value in vae.scale))
        self.assertEqual(len({id(value) for value in instances}), 4)
        self.assertTrue(all(call["dtype"] == torch.float32 for call in calls))
        self.assertTrue(all(signature["scale"] == signatures[0]["scale"] for signature in signatures))
        fresh, _ = precision.fresh_vae(factory, precision.CASES[0], torch.device("cpu"))
        self.assertEqual(float(fresh.model.norm.gamma.flatten()[0]), float(torch.tensor(.1234567)))
        self.assertNotEqual(float(fresh.model.norm.gamma.flatten()[0]), float(instances[1].model.norm.gamma.flatten()[0]))

    def test_all_bf16_changes_norm_and_other_weights_but_not_scale(self):
        vae, signature = precision.fresh_vae(ToyVAE, precision.CASES[1], torch.device("cpu"))
        self.assertEqual(set(signature["parameter_elements_by_dtype"]), {"torch.bfloat16"})
        self.assertEqual(set(signature["rms_norm_parameter_elements_by_dtype"]), {"torch.bfloat16"})
        self.assertEqual(vae.model.normalization_buffer.dtype, torch.bfloat16)
        self.assertTrue(all(value.dtype == torch.float32 for value in vae.scale))

    def test_conv_only_preserves_fp32_norm_other_parameters_and_buffers(self):
        vae, signature = precision.fresh_vae(ToyVAE, precision.CASES[3], torch.device("cpu"))
        self.assertEqual(vae.model.conv2.weight.dtype, torch.bfloat16)
        self.assertEqual(vae.model.conv3.bias.dtype, torch.bfloat16)
        self.assertEqual(vae.model.norm.gamma.dtype, torch.float32)
        self.assertEqual(vae.model.other.weight.dtype, torch.float32)
        self.assertEqual(vae.model.normalization_buffer.dtype, torch.float32)
        self.assertEqual(set(signature["parameter_elements_by_dtype"]), {"torch.bfloat16", "torch.float32"})

    def test_channels_last_does_not_change_weight_values_or_scale(self):
        standard, normal = precision.fresh_vae(ToyVAE, precision.CASES[1], torch.device("cpu"))
        formatted, layout = precision.fresh_vae(ToyVAE, precision.CASES[2], torch.device("cpu"))
        self.assertTrue(formatted.model.conv3.weight.is_contiguous(memory_format=torch.channels_last_3d))
        self.assertTrue(torch.equal(standard.model.conv3.weight, formatted.model.conv3.weight))
        self.assertEqual(normal["effective_state_sha256"], layout["effective_state_sha256"])
        self.assertEqual(normal["scale"], layout["scale"])

    def test_existing_norm_fp32_parameter_promotes_bf16_activation(self):
        x = torch.ones(1, 2, 3, 4, 5, dtype=torch.bfloat16)
        norm = RMS_norm(2, images=False)
        self.assertEqual(norm(x).dtype, torch.float32)
        norm.to(dtype=torch.bfloat16)
        self.assertEqual(norm(x).dtype, torch.bfloat16)

    def test_nonoriginal_weight_or_scale_precision_is_rejected(self):
        def bad_weights(**kwargs):
            vae = ToyVAE(**kwargs); vae.model.to(dtype=torch.bfloat16); return vae
        def bad_scale(**kwargs):
            vae = ToyVAE(**kwargs); vae.scale[0] = vae.scale[0].bfloat16(); return vae
        for factory in (bad_weights, bad_scale):
            with self.subTest(factory=factory.__name__), self.assertRaises(ValueError):
                precision.fresh_vae(factory, precision.CASES[0], torch.device("cpu"))

    def test_stream_2_plus_1_reset_and_finite_result(self):
        vae = DecodeDouble()
        prediction, timing = decode(vae)
        self.assertEqual(prediction.shape, (9, 2, 3, 3))
        self.assertEqual(prediction.dtype, np.uint8)
        self.assertEqual(vae.chunks, [2, 1])
        self.assertEqual((vae.begins, vae.ends), (1, 1))
        self.assertEqual(timing["nonfinite_raw_elements_per_chunk"], [0, 0])
        self.assertEqual(len(timing["chunk_seconds"]), 2)
        again, _ = decode(vae)
        self.assertTrue(np.array_equal(prediction, again))
        self.assertEqual((vae.begins, vae.ends), (2, 2))

    def test_inf_is_rejected_before_clamp_and_nan_before_uint8(self):
        for invalid in (float("inf"), -float("inf"), float("nan")):
            vae = DecodeDouble(invalid=invalid)
            with self.subTest(invalid=invalid), self.assertRaises(precision.NonfiniteDecodeError) as raised:
                decode(vae)
            self.assertEqual(raised.exception.counts, [1, 0])
            self.assertEqual((vae.begins, vae.ends), (1, 1))

    def test_decoder_exception_still_resets_state(self):
        vae = DecodeDouble(error_on_second=True)
        with self.assertRaisesRegex(RuntimeError, "decoder failed"):
            decode(vae)
        self.assertEqual((vae.begins, vae.ends), (1, 1))
        self.assertEqual(vae.index, 0)

    def test_latent_casting_is_not_an_allowed_experiment_axis(self):
        with self.assertRaisesRegex(ValueError, "FP32"):
            decode(DecodeDouble(), torch.zeros(1, 48, 3, 2, 3, dtype=torch.bfloat16))

    def test_only_same_four_fixed_olddev_windows_are_accepted(self):
        manifest, diagnostic = metadata_fixture()
        self.assertEqual(len(precision.fixed_olddev_samples(manifest, diagnostic)), 4)
        for mode in ("test", "another_window", "wrong_route"):
            altered = copy.deepcopy(diagnostic)
            if mode == "test":
                altered["plan"]["samples"][0] = {"sample_id": "sealed", "route": "test-route", "partition": "test"}
            elif mode == "another_window":
                altered["plan"]["samples"][0]["sample_id"] = "r0-1"
            else:
                altered["plan"]["samples"][0]["route"] = "fake"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                precision.fixed_olddev_samples(manifest, altered)

    def test_failed_arm_never_publishes_partial_quality_or_speed_aggregate(self):
        rows = [{"status": "complete", "timings": [{"decode_seconds": .5}], "max_repeat_rgb_delta": 0,
            "vs_truth": {"lpips": .1, "ssim": .9, "psnr_db": 30.},
            "vs_fp32_reference": {"lpips": .001, "ssim": .999, "psnr_db": 50.}} for _ in range(4)]
        self.assertEqual(precision.case_summary(rows)["status"], "complete")
        summary = precision.case_summary(rows[:2], {"type": "NonfiniteDecodeError"})
        self.assertEqual(summary["status"], "failed")
        self.assertIsNone(summary["quality_aggregate"])
        self.assertIsNone(summary["timing_aggregate"])
        self.assertNotIn("vs_truth", summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
