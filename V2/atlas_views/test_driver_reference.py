"""Host-only checks. Synthetic candidates exercise scoring, never model performance."""
from copy import deepcopy
import json
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from . import driver_reference as ref


def _fixture(row):
    with np.load(ref.DATASET / (row["key"] + ".npz"), allow_pickle=False) as z:
        times, speeds, can = [z[k][3::4].tolist() for k in
                              ("history_time_s", "history_speed_mps", "history_speed_time_s")]
    horizons = np.arange(1, 9) * .5
    cv = np.column_stack((speeds[-1] * horizons, np.zeros(8)))
    return dict(history_timestamp_s=times, history_speed_mps=speeds, speed_timestamp_s=can,
                horizon_seconds=horizons.tolist(), scores=[0., .7, -.1], selected=1,
                trajectories=np.stack([cv, cv + [0., 1.], cv - [0., 1.]]).tolist())


def _vector_rotation_reference(folder, anchor, step=10):
    """Cross-check the matrix implementation using quaternion-vector products."""
    positions = np.load(folder / "global_pose/frame_positions", allow_pickle=False)
    q = np.load(folder / "global_pose/frame_orientations", allow_pickle=False)[anchor]
    q = q / np.linalg.norm(q)
    r = -q[1:]
    v = positions[anchor+step:anchor+81:step] - positions[anchor]
    v = v + 2 * np.cross(r, q[0] * v + np.cross(r, v))
    return v[:, :2] * [1., -1.]


class TestDriverReference(TestCase):
    def test_no_input_no_reference(self):
        with patch.object(ref, "trajectory_reference", side_effect=AssertionError):
            for source, data in [("day", None), ("night", {"status": "failed"}),
                                 ("nuscenes", {}), ("/tmp/photo.png", {})]:
                result = ref.driver_reference(source, data)
                self.assertFalse(result["available"])
                self.assertIsNone(result["trajectory"])
                self.assertIsNone(result["ade_m"])

    @skipUnless((ref.DATASET / "index.json").is_file(), "需要本地 comma2k19 片段清单")
    def test_mismatched_inputs(self):
        day = next(r for r in ref._read(ref.DATASET / "index.json") if r["key"] == "tr2")
        data = _fixture(day)
        with patch.object(ref, "trajectory_reference", side_effect=AssertionError):
            self.assertFalse(ref.driver_reference("night", data)["available"])
            for field, value in (("cutoff_frame", 999), ("source_sha256", "unmatched"),
                                 ("key", "ts1"), ("available", False), ("frame", "y right")):
                self.assertFalse(ref.driver_reference("day", {**data, field: value})["available"])
            for key in ("history_timestamp_s", "history_speed_mps", "speed_timestamp_s"):
                bad = deepcopy(data)
                bad[key][0] += .25
                self.assertFalse(ref.driver_reference("day", bad)["available"])
            with patch.object(ref, "RAW_CACHE", ref.DATASET / "absent"):
                self.assertFalse(ref.driver_reference("day", data)["available"])

    @skipUnless(ref.RAW_CACHE.is_dir() and (ref.DATASET / "index.json").is_file(),
                "需要宿主机上的原始定位与视频")
    def test_all_local_recordings(self):
        rows = ref._read(ref.DATASET / "index.json")
        self.assertEqual(len(rows), 23)
        self.assertEqual(len({r["route"] for r in rows}), 8)
        for row in rows:
            with self.subTest(clip=row["key"]):
                data = _fixture(row)
                frozen = deepcopy(data)
                result = ref.driver_reference("ds-" + row["key"], data)
                self.assertEqual(data, frozen)
                self.assertTrue(result["available"], result["reason"])
                json.dumps(result, allow_nan=False)
                self.assertLessEqual(result["max_alignment_error_ms"], 25.)
                folder = ref.RAW_CACHE / result["snapshot"] / "raw_data" / row["folder"]
                xy = _vector_rotation_reference(folder, row["anchor"])
                np.testing.assert_allclose(result["trajectory"], xy, atol=1e-10, rtol=0)
                endpoint = result["recorded_08"]
                self.assertEqual(endpoint["frame"],row["anchor"]+16)
                self.assertLessEqual(abs(endpoint["time_error_ms"]),25.)
                np.testing.assert_allclose(endpoint["xy_m"],
                    _vector_rotation_reference(folder, row["anchor"], 16)[0], atol=1e-10, rtol=0)
                for candidate, prefix in ((1, ""), (0, "baseline_")):
                    delta = data["trajectories"][candidate] - xy
                    errors = np.hypot(delta[:, 0], delta[:, 1])
                    self.assertAlmostEqual(result[prefix+"ade_m"], np.mean(errors), places=10)
                    self.assertAlmostEqual(result[prefix+"fde_m"], errors[-1], places=10)
                for name, key in ref.ALIASES.items():
                    if key != row["key"]:
                        continue
                    self.assertEqual(ref.driver_reference(name, data), {**result, "source": name})
                    wrong = {**data, "selected": 0}
                    self.assertFalse(ref.driver_reference(name, wrong)["available"])
                    with patch.object(ref, "AUDIT", ref.DATASET / "index.json"):
                        self.assertFalse(ref.driver_reference(name, data)["available"])
