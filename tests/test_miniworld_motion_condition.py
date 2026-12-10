"""CPU geometry/causality checks for the explicit CAN motion hypothesis."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]

import torch

from miniworld.conditioning.poses import _split_pose16, _compute_rays, downsample_poses_to_latent
from miniworld_experiment_condition import condition_for_expanded
from miniworld_motion_condition import causal_current_speed, condition_for_motion, forward_w2c_poses


def sample(sample_id="a", route="car|2018-01-01--10-00-00", speed=20.):
    return {"sample_id": sample_id, "route": route, "partition": "dev", "split": "val",
            "initial_latent": torch.zeros(1, 48, 1, 2, 3),
            "intrinsic": torch.tensor([[40., 0., 24.], [0., 40., 16.], [0., 0., 1.]]),
            "uve_features": torch.randn(4, 384, 2, 3, generator=torch.Generator().manual_seed(17)),
            "history_timestamp_s": torch.tensor([1., 1.1, 1.2, 1.3], dtype=torch.float64),
            "history_speed_timestamp_s": torch.tensor([.98, 1.08, 1.18, 1.28], dtype=torch.float64),
            "history_speed_mps": torch.full((4,), speed), "cutoff_timestamp_s": 1.3}


class NoFutureReads(dict):
    def __getitem__(self, key):
        if key in {"rgb", "target_latents", "timestamp_s", "future_xy_m", "future_dt_s", "poses", "optimized_poses", "can_cv_xy_m"}:
            raise AssertionError(f"Forbidden future/offline-optimized data read: {key}")
        return super().__getitem__(key)


def condition(value, scale=.01, **kwargs):
    return condition_for_motion(value, rollout_frames=3, fps=10., units_per_meter=scale, device="cpu", **kwargs)


class MotionConditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_w2c_layout_direction_and_forward_projection(self):
        value = sample()
        raw = forward_w2c_poses(value["intrinsic"], height=32, width=48, raw_frames=9, fps=10.,
                                speed_mps=20., units_per_meter=.1)
        rotation, translation, k = _split_pose16(raw)
        torch.testing.assert_close(rotation, torch.eye(3)[None, None].expand(1, 9, 3, 3), rtol=0, atol=0)
        torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(1, 9), rtol=0, atol=0)
        self.assertAlmostEqual(float(translation[0, -1, 2]), -1.6, places=6)
        torch.testing.assert_close(translation[:, :, :2], torch.zeros(1, 9, 2), rtol=0, atol=0)
        origins, directions = _compute_rays(rotation, translation, k, 2, 3)
        torch.testing.assert_close(origins[0, -1, :, :, 2], torch.full((2, 3), 1.6), atol=1e-6, rtol=0)
        torch.testing.assert_close(directions[:, :1].expand_as(directions), directions, atol=0, rtol=0)
        # A fixed off-axis point moves away from image center when the camera
        # approaches it. Reversed T or malformed [R|t] would violate this.
        point = torch.tensor([1., 0., 10.])
        first = rotation[0, 0] @ point + translation[0, 0]
        last = rotation[0, -1] @ point + translation[0, -1]
        self.assertGreater(float(last[0] / last[2]), float(first[0] / first[2]))

    def test_latent_pose_groups_preserve_four_distinct_future_times(self):
        raw = forward_w2c_poses(sample()["intrinsic"], height=32, width=48, raw_frames=9,
                                fps=10., speed_mps=10., units_per_meter=1.)
        grouped = downsample_poses_to_latent(raw, 3)
        # Last element in row-major 3x4 is world-to-camera z translation.
        torch.testing.assert_close(grouped[0, :, :, -1], torch.tensor([[0., 0., 0., 0.], [-1., -2., -3., -4.], [-5., -6., -7., -8.]]))

    def test_zero_speed_and_zero_scale_reproduce_static_ray_contract(self):
        for value, scale in ((sample(speed=0.), .01), (sample(speed=20.), 0.)):
            for mode in ("correct", "zero", "none"):
                actual, metadata = condition(value, scale=scale, feature_mode=mode)
                expected = condition_for_expanded(value, rollout_frames=3, mode=mode, device="cpu")
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(metadata["final_forward_distance_model_units"], 0.)
                self.assertFalse(metadata["normalize_trans"])

    def test_only_latest_causal_can_value_controls_the_extrapolation(self):
        value = sample(speed=20.)
        expected, meta = condition(value)
        changed = copy.deepcopy(value)
        changed["history_speed_mps"][:-1] = 1.
        actual, _ = condition(changed)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(meta["speed_mps"], 20.)
        self.assertAlmostEqual(meta["speed_age_s"], .02)
        self.assertEqual(meta["query_offsets_s"], [i / 10 for i in range(9)])
        changed["history_speed_mps"][-1] = 30.
        faster, other = condition(changed)
        self.assertFalse(torch.equal(faster[:, :, :720], expected[:, :, :720]))
        self.assertEqual(other["final_forward_distance_m"], 24.)
        torch.testing.assert_close(faster[:, :, 720:], expected[:, :, 720:], rtol=0, atol=0)

    def test_future_values_and_offline_pose_fields_cannot_change_condition(self):
        value = sample()
        expected, meta = condition(value)
        value.update({"rgb": object(), "target_latents": float("nan"), "timestamp_s": [-100., 99999.],
                      "future_xy_m": torch.full((8, 2), 1e9), "future_dt_s": [-1.],
                      "poses": object(), "optimized_poses": object(), "can_cv_xy_m": torch.full((8, 2), 1e9)})
        actual, actual_meta = condition(NoFutureReads(value))
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual_meta, meta)

    def test_missing_future_stale_or_reversed_can_times_fail(self):
        value = sample()
        del value["history_speed_timestamp_s"]
        with self.assertRaises(KeyError):
            condition(value)
        for times in ([.98, 1.08, 1.18, 1.31], [.98, 1.08, 1.18, 1.19], [.98, 1.08, 1.07, 1.28]):
            value = sample()
            value["history_speed_timestamp_s"] = torch.tensor(times, dtype=torch.float64)
            with self.subTest(times=times), self.assertRaises(ValueError):
                causal_current_speed(value)
        value = sample()
        value["history_speed_timestamp_s"][0] = 1.01  # before final cutoff, but after its image
        with self.assertRaisesRegex(ValueError, "future"):
            condition(value)

    def test_wrong_feature_donor_does_not_replace_recipient_speed(self):
        own, donor = sample(speed=20.), sample("b", "car|2018-01-02--10-00-00", speed=60.)
        donor["uve_features"] += 1
        correct, meta = condition(own)
        wrong, wrong_meta = condition(own, feature_mode="wrong", donor=donor)
        self.assertTrue(torch.equal(correct[:, :, :720], wrong[:, :, :720]))
        self.assertFalse(torch.equal(correct[:, :, 720:], wrong[:, :, 720:]))
        self.assertEqual(wrong_meta["speed_mps"], meta["speed_mps"])
        self.assertEqual(wrong_meta["speed_mps"], 20.)

    def test_scale_is_explicit_nonnegative_and_speed_is_not_normalized_away(self):
        value = sample()
        with self.assertRaises(TypeError):
            condition_for_motion(value, rollout_frames=3, device="cpu")
        for invalid in (-.01, float("nan"), float("inf")):
            with self.subTest(scale=invalid), self.assertRaises(ValueError):
                condition(value, scale=invalid)
        low = forward_w2c_poses(value["intrinsic"], height=32, width=48, raw_frames=9, fps=10., speed_mps=10., units_per_meter=.01)
        high = forward_w2c_poses(value["intrinsic"], height=32, width=48, raw_frames=9, fps=10., speed_mps=20., units_per_meter=.01)
        torch.testing.assert_close(high[:, :, -1], low[:, :, -1] * 2, rtol=0, atol=0)
        _, meta = condition(value)
        self.assertIn("no established", meta["scale_status"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
