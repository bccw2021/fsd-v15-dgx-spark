"""Regression checks for independent evaluation days and expanded temporal scope."""
from datetime import date, timedelta
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_comma_pilot import rank
from prepare_miniworld_expanded import choose_spread_windows, completion_candidates, recording_day, select_expanded_routes


def metadata():
    t = np.arange(1200, dtype=np.float64) * .05 + 100
    xyz = np.column_stack(((t - t[0]) * 10, np.zeros(len(t)), np.zeros(len(t))))
    return t, xyz, np.tile([1., 0., 0., 0.], (len(t), 1)), t - .01, np.full(len(t), 10.)


def entries():
    rows, split = [], {}
    for day_index in range(100):
        day = str(date(2018, 1, 1) + timedelta(days=day_index))
        for car in ("car1", "car2"):
            route = f"{car}|{day}--10-00-00"
            split[route] = "val" if int(rank(day, 17)[:8], 16) % 5 == 0 else "train"
            rows.append({"route": route, "folder": route + "/0", "split": split[route], "archive": "fixture.zip"})
    return rows, split


class ExpandedDataTests(unittest.TestCase):
    def test_spread_includes_late_segment_and_disjoint_label_support(self):
        windows, info = choose_spread_windows(*metadata(), count=8)
        self.assertEqual(len(windows), 8)
        self.assertGreater(info["valid_disjoint_candidates"], 8)
        self.assertGreater(windows[-1]["cutoff_timestamp_s"] - windows[0]["cutoff_timestamp_s"], 45)
        for previous, current in zip(windows, windows[1:]):
            self.assertGreater(current["history_timestamp_s"][0], previous["label_support_end_timestamp_s"])
        for window in windows:
            self.assertTrue(np.all(np.asarray(window["history_speed_timestamp_s"]) <= window["history_timestamp_s"]))
            self.assertEqual(window["raw_frame_indices"][0], window["history_raw_frame_indices"][-1])

    def test_dev_test_recording_days_are_isolated_and_prior_day_is_not_test(self):
        rows, split = entries()
        prior = next(route for route in split if split[route] == "val")
        selection, days = select_expanded_routes(rows, split, prior_val_routes=[prior])
        self.assertEqual([len([r for r in selection if r["eval_partition"] == p]) for p in ("train", "dev", "test")], [24, 4, 4])
        self.assertIn(recording_day(prior), days["dev"])
        self.assertNotIn(recording_day(prior), days["test"])
        self.assertFalse(set(days["dev"]) & set(days["test"]))
        self.assertFalse(set(days["train"]) & (set(days["dev"]) | set(days["test"])))
        self.assertEqual(len(days["train"]), 24)
        for row in selection:
            self.assertEqual(row["split"], split[row["route"]])

    def test_selection_order_does_not_depend_on_archive_enumeration(self):
        rows, split = entries()
        a = select_expanded_routes(rows, split)
        b = select_expanded_routes(list(reversed(rows)), split)
        self.assertEqual(a, b)

    def test_prior_days_beyond_dev_budget_still_excluded_from_test(self):
        rows, split = entries()
        prior = [r for r in split if split[r] == "val"][:12]
        _, days = select_expanded_routes(rows, split, prior_val_routes=prior)
        self.assertFalse({recording_day(r) for r in prior} & set(days["test"]))

    def test_insufficient_valid_temporal_support_fails_explicitly(self):
        values = list(metadata())
        values[3] += 1000
        with self.assertRaisesRegex(ValueError, "Only 0 disjoint"):
            choose_spread_windows(*values, count=8)

    def test_gap_outside_requested_rgb_still_rejects_support_interval(self):
        values = list(metadata())
        values[0][100:] += .1
        windows, info = choose_spread_windows(*values, count=8)
        self.assertGreater(info.get("native_timestamp_gap", 0), 0)
        self.assertTrue(all(not (w["history_raw_frame_indices"][0] < 100 <= w["trajectory_label_raw_frame_indices"][-1])
                            for w in windows))

    def test_completion_order_excludes_failed_dates_and_is_metrics_independent(self):
        rows, split = entries()
        selected, _ = select_expanded_routes(rows, split)
        prior_val = next(r for r in split if split[r] == "val")
        prior = {"route_selection": selected, "samples": [], "route_split": split,
                 "prior_pilot": {"validation_days_excluded_from_test": [recording_day(prior_val)]}}
        actual = completion_candidates(rows, prior)
        changed = {**prior, "model_metrics": {"LPIPS": float('inf'), "PSNR": -100}}
        self.assertEqual(actual, completion_candidates(list(reversed(rows)), changed))
        used = {r["recording_day"] for r in selected}
        for part, candidates in actual.items():
            self.assertFalse({r["recording_day"] for r in candidates} & used)
            self.assertTrue(all(r["split"] == ("train" if part == "train" else "val") for r in candidates))
        self.assertNotIn(recording_day(prior_val), {r["recording_day"] for r in actual["test"]})


if __name__ == "__main__":
    unittest.main()
