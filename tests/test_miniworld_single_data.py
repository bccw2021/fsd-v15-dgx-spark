"""Causality, split isolation, temporal rejection and image calibration checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_miniworld_single import NATIVE_INTRINSIC, choose_windows, crop_geometry
from prepare_comma_pilot import rank


def fixture():
    times = np.arange(400, dtype=np.float64) * .05 + 100
    positions = np.column_stack(((times - times[0]) * 10, np.zeros(400), np.zeros(400)))
    orientation = np.tile([1., 0., 0., 0.], (400, 1))
    can_times = times - .01
    can_speed = np.full(400, 10.)
    return times, positions, orientation, can_times, can_speed


class SingleCameraDataTests(unittest.TestCase):
    def test_causal_history_and_disjoint_full_label_support(self):
        windows, _ = choose_windows(*fixture())
        self.assertEqual(len(windows), 2)
        for w in windows:
            self.assertEqual(w["history_raw_frame_indices"][-1], w["raw_frame_indices"][0])
            self.assertLessEqual(max(w["history_timestamp_s"]), w["cutoff_timestamp_s"])
            self.assertTrue(np.all(np.asarray(w["history_speed_timestamp_s"]) <= w["history_timestamp_s"]))
            np.testing.assert_allclose(w["future_xy_m"], np.column_stack((np.arange(1, 9) * 5., np.zeros(8))))
            np.testing.assert_allclose(w["future_xy_m"], w["can_cv_xy_m"])
        self.assertGreater(windows[1]["history_timestamp_s"][0], windows[0]["label_support_end_timestamp_s"])

    def test_future_speed_changes_do_not_change_first_input(self):
        values = list(fixture())
        expected, _ = choose_windows(*values, count=1)
        values[-1] = values[-1].copy()
        values[-1][values[-2] > expected[0]["cutoff_timestamp_s"]] = 30
        actual, _ = choose_windows(*values, count=1)
        self.assertEqual(expected[0]["history_speed_mps"], actual[0]["history_speed_mps"])

    def test_gap_in_unsampled_frame_rejects_window(self):
        values = list(fixture())
        values[0] = values[0].copy()
        values[0][41:] += .1
        windows, rejected = choose_windows(*values, count=1)
        self.assertGreater(windows[0]["cutoff_frame_index"], 40)
        self.assertGreater(rejected["native_timestamp_gap"], 0)

    def test_no_future_can_fallback(self):
        values = list(fixture())
        values[3] = values[3] + 100
        windows, rejected = choose_windows(*values)
        self.assertEqual(windows, [])
        self.assertGreater(rejected["no_recent_past_CAN"], 0)

    def test_crop_intrinsics_match_pixel_center_transform(self):
        crop, affine = crop_geometry()
        self.assertEqual(crop, (1, 105, 1163, 769))
        self.assertAlmostEqual(affine[0, 0], affine[1, 1])
        point = np.array([.1, -.2, 1.])
        native_uv = NATIVE_INTRINSIC @ point
        actual = (affine @ NATIVE_INTRINSIC) @ point
        scale = 448 / (crop[2] - crop[0])
        expected = (native_uv[:2] - crop[:2] + .5) * scale - .5
        np.testing.assert_allclose(actual[:2], expected)

    def test_complete_day_split_rule_is_route_independent(self):
        routes = ["car1|2018-08-18--18-20-55", "car2|2018-08-18--10-00-00"]
        labels = [int(rank(r.split("|")[1][:10], 17)[:8], 16) % 5 for r in routes]
        self.assertEqual(labels[0], labels[1])

    def test_invalid_wan_length_and_nonfinite_metadata(self):
        with self.assertRaises(ValueError):
            choose_windows(*fixture(), video_frames=8)
        values = list(fixture())
        values[1][0, 0] = np.nan
        with self.assertRaises(ValueError):
            choose_windows(*values)


if __name__ == "__main__":
    unittest.main()
