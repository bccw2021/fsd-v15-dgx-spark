"""CPU geometry, visibility and causality checks for the forward-view prior."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from miniworld_geometry_prior import causal_speed, forward_splat, predict_geometry_prior


def example(height=9, width=13):
    rng = np.random.default_rng(17)
    return {"rgb": rng.integers(0, 256, (9, height, width, 3), dtype=np.uint8),
            "depth_m": np.full((height, width), 10., dtype=np.float32),
            "intrinsic": np.array([[8., 0, (width-1)/2], [0, 8., (height-1)/2], [0, 0, 1.]]),
            "history_timestamp_s": np.array([9.7, 9.8, 9.9, 10.]),
            "history_speed_timestamp_s": np.array([9.68, 9.78, 9.88, 9.98]),
            "history_speed_mps": np.array([1., 2., 3., 4.]), "cutoff_timestamp_s": 10.}


class GeometryPriorTests(unittest.TestCase):
    def test_zero_motion_is_pixel_identity_even_for_invalid_depth(self):
        sample = example()
        sample["depth_m"][0, :4] = [0, -1, np.inf, np.nan]
        result = predict_geometry_prior(sample, translation_gain=0)
        np.testing.assert_array_equal(result["frames"], np.repeat(sample["rgb"][:1], 9, axis=0))
        self.assertTrue(result["valid"].all())

    def test_seed_exact_and_shape(self):
        sample = example()
        out = predict_geometry_prior(sample)
        self.assertEqual(out["frames"].shape, (9, 9, 13, 3))
        self.assertEqual(out["valid"].shape, (9, 9, 13))
        np.testing.assert_array_equal(out["frames"][0], sample["rgb"][0])
        self.assertEqual(out["metadata"]["query_offsets_s"], [i/10 for i in range(9)])

    def test_forward_motion_expands_off_axis_points(self):
        rgb = np.zeros((1, 9, 3), np.uint8)
        rgb[0, 5] = [255, 0, 0]
        depth = np.zeros((1, 9)); depth[0, 5] = 2
        k = np.array([[1, 0, 4], [0, 1, 0], [0, 0, 1.]])
        out = forward_splat(rgb, depth, k, forward_distance_m=1.)
        np.testing.assert_array_equal(out["warped_rgb"][0, 6], [255, 0, 0])
        self.assertFalse(out["valid"][0, 5])

    def test_near_point_moves_more_than_far_point(self):
        rgb = np.zeros((1, 15, 3), np.uint8); rgb[0, 9] = [255, 0, 0]
        k = np.array([[1, 0, 7], [0, 1, 0], [0, 0, 1.]])
        means = []
        for z in (2., 5.):
            depth = np.zeros((1, 15)); depth[0, 9] = z
            out = forward_splat(rgb, depth, k, forward_distance_m=1.)
            weight = out["weight_sum"][0]
            means.append(float((weight*np.arange(15)).sum()/weight.sum()))
        self.assertGreater(means[0], means[1])
        self.assertAlmostEqual(means[0], 11.)
        self.assertAlmostEqual(means[1], 9.5)

    def test_zbuffer_rejects_occluded_far_colour(self):
        rgb = np.zeros((1, 7, 3), np.uint8)
        rgb[0, 2] = [255, 0, 0]; rgb[0, 3] = [0, 0, 255]
        depth = np.zeros((1, 7)); depth[0, 2] = 2; depth[0, 3] = 4
        k = np.eye(3)
        out = forward_splat(rgb, depth, k, forward_distance_m=1.)
        np.testing.assert_array_equal(out["warped_rgb"][0, 4], [255, 0, 0])
        self.assertEqual(out["target_depth_m"][0, 4], 1.)

    def test_bilinear_splat_weights_sum_to_one_for_interior_point(self):
        rgb = np.zeros((7, 7, 3), np.uint8); rgb[2, 2] = [30, 60, 90]
        depth = np.zeros((7, 7)); depth[2, 2] = 5.
        out = forward_splat(rgb, depth, np.eye(3), forward_distance_m=1.)
        self.assertAlmostEqual(float(out["weight_sum"].sum()), 1.)
        self.assertEqual(int(out["valid"].sum()), 4)
        np.testing.assert_array_equal(out["warped_rgb"][out["valid"]], np.tile([30, 60, 90], (4, 1)))

    def test_holes_explicit_and_current_fill_is_exact(self):
        sample = example()
        sample["depth_m"][:] = np.inf
        current = predict_geometry_prior(sample, fill="current")
        black = predict_geometry_prior(sample, fill="black")
        self.assertFalse(current["valid"][1:].any())
        np.testing.assert_array_equal(current["frames"][1:], np.repeat(sample["rgb"][:1], 8, axis=0))
        self.assertFalse(black["frames"][1:].any())
        self.assertTrue(np.isinf(current["target_depth_m"][1:]).all())

    def test_behind_camera_and_extreme_projection_are_discarded(self):
        sample = example()
        sample["depth_m"][:] = 1e-5
        sample["depth_m"][0, 0] = 1.0002
        out = forward_splat(sample["rgb"][0], sample["depth_m"], sample["intrinsic"], forward_distance_m=1.)
        self.assertFalse(out["valid"].any())

    def test_future_fields_and_rgb_do_not_affect_prediction(self):
        sample = example()
        changed = copy.deepcopy(sample)
        changed["rgb"][1:] = 255 - changed["rgb"][1:]
        changed.update(timestamp_s=np.arange(9)*1000, future_xy_m=np.full((8, 2), np.nan),
                       future_speed_mps=np.full(8, 70), optimized_pose=np.full((9, 4, 4), np.inf))
        a, b = predict_geometry_prior(sample), predict_geometry_prior(changed)
        for key in ("frames", "warped_rgb", "valid", "target_depth_m"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(a["metadata"], b["metadata"])

    def test_depth_and_translation_scale_ratio(self):
        sample = example()
        a = predict_geometry_prior(sample, depth_scale=1., translation_gain=.5, visibility_atol_m=0.)
        b = predict_geometry_prior(sample, depth_scale=2., translation_gain=1., visibility_atol_m=0.)
        np.testing.assert_array_equal(a["frames"], b["frames"])
        np.testing.assert_array_equal(a["valid"], b["valid"])

    def test_latest_speed_is_used(self):
        sample = example()
        self.assertEqual(causal_speed(sample)["speed_mps"], 4.)
        changed = copy.deepcopy(sample); changed["history_speed_mps"][-1] = 0.
        out = predict_geometry_prior(changed)
        np.testing.assert_array_equal(out["frames"], np.repeat(sample["rgb"][:1], 9, axis=0))

    def test_future_or_stale_can_rejected(self):
        for value in (10.01, 9.8):
            sample = example(); sample["history_speed_timestamp_s"][-1] = value
            with self.assertRaises(ValueError): predict_geometry_prior(sample)

    def test_noncausal_or_reversed_image_history_rejected(self):
        for value in (10.1, 9.8):
            sample = example(); sample["history_timestamp_s"][-1] = value
            with self.assertRaises(ValueError): predict_geometry_prior(sample)

    def test_missing_can_provenance_rejected(self):
        sample = example(); del sample["history_speed_timestamp_s"]
        with self.assertRaises(KeyError): predict_geometry_prior(sample)

    def test_invalid_scale_speed_and_parameters_rejected(self):
        for kwargs in ({"depth_scale": 0}, {"translation_gain": -1}, {"fps": 0},
                       {"future_frames": True}, {"fill": "invent"}, {"visibility_rtol": -1}):
            with self.assertRaises(ValueError): predict_geometry_prior(example(), **kwargs)
        for speed in (-1, 71, np.nan):
            sample = example(); sample["history_speed_mps"][-1] = speed
            with self.assertRaises(ValueError): predict_geometry_prior(sample)

    def test_wrong_pixel_grid_and_skew_rejected(self):
        sample = example(); sample["depth_m"] = np.ones((2, 3))
        with self.assertRaises(ValueError): predict_geometry_prior(sample)
        sample = example(); sample["intrinsic"][0, 1] = .1
        with self.assertRaises(ValueError): predict_geometry_prior(sample)


if __name__ == "__main__":
    unittest.main()
