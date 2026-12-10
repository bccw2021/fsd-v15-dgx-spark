"""Check fresh-test isolation and causal-only motion sidecar extraction."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_miniworld_motion import QUERY_FRAME_DT_S, causal_motion_record, new_test_candidates


class MotionDataTests(unittest.TestCase):
    def test_future_values_are_never_read_and_query_times_are_fixed(self):
        class ObservationsOnly(dict):
            def __getitem__(self, key):
                if key in {"timestamp_s", "future_dt_s", "future_xy_m", "rgb", "frame_positions"}:
                    raise AssertionError("Future supervision read")
                return super().__getitem__(key)
        values = ObservationsOnly(history_speed_mps=np.arange(4.) + 10,
                                  history_timestamp_s=np.arange(4.) / 10 + 100,
                                  history_speed_timestamp_s=np.arange(4.) / 10 + 99.99,
                                  cutoff_timestamp_s=100.3)
        output = causal_motion_record("sample", values)
        self.assertEqual(output["query_frame_dt_s"], QUERY_FRAME_DT_S)
        self.assertEqual(output["history_speed_mps"], [10.,11.,12.,13.])

    def test_future_or_stale_CAN_is_rejected(self):
        values = dict(history_speed_mps=np.full(4,10.), history_timestamp_s=np.arange(4.) / 10 + 100,
                      history_speed_timestamp_s=np.arange(4.) / 10 + 100.01, cutoff_timestamp_s=100.3)
        with self.assertRaisesRegex(ValueError, "never from the future"):
            causal_motion_record("sample", values)
        values["history_speed_timestamp_s"] -= .2
        with self.assertRaisesRegex(ValueError, "never from the future"):
            causal_motion_record("sample", values)

    def test_new_test_excludes_prior_actual_screened_and_pilot_days(self):
        days = [f"2018-01-{index:02d}" for index in range(1,9)]
        rows = [{"route": f"car|{day}--10-00-00", "folder": f"Chunk/car|{day}--10-00-00/0", "split": "val", "archive": "x"} for day in days]
        prior = {"samples": [{"recording_day":days[0]}], "route_selection":[{"recording_day":days[1]}],
                 "completion":{"rejected_routes":[{"recording_day":days[2]}]},
                 "prior_pilot":{"validation_days_excluded_from_test":[days[3]]},
                 "route_split":{r["route"]:"val" for r in rows}}
        first, retired = new_test_candidates(rows,prior)
        changed = {**prior,"model_metrics":{"LPIPS":0.}}
        second, _ = new_test_candidates(list(reversed(rows)),changed)
        self.assertEqual(first,second)
        self.assertEqual(set(retired),set(days[:4]))
        self.assertEqual({r["recording_day"] for r in first},set(days[4:]))


if __name__ == "__main__":
    unittest.main()
