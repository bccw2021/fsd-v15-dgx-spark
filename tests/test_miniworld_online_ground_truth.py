"""Synthetic CPU reference/timing/metric tests, including independent rotation."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import miniworld_online_ground_truth as gt


def fixture(directory, yaw=.7, dt=.05):
    times = 1000. + np.arange(120)*dt
    elapsed = np.arange(120)*dt
    positions = np.column_stack((6e6 + 3*elapsed, 100 + .4*elapsed**2, -20 + .2*elapsed))
    axis = np.array([1., -2., 3.]); axis /= np.linalg.norm(axis)
    q = np.r_[np.cos(yaw/2), np.sin(yaw/2)*axis]
    orientations = np.tile(q, (120, 1))
    arrays = dict(zip(gt.RAW_FILES, (times, positions, orientations)))
    for name, array in arrays.items():
        path = Path(directory)/name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f: np.save(f, array, allow_pickle=False)
    return arrays


def save_array(directory, name, value):
    with (Path(directory)/name).open("wb") as f: np.save(f, value, allow_pickle=False)


def driver_for(reference):
    truth = np.asarray(reference["target_xy_m"])
    paths = np.stack((truth + [3., 4.], truth, truth + [1., 0.]))
    t = reference["timestamp_s"]
    return {"status": "ready", "trajectories": paths.tolist(), "scores": [.9, .2, .1],
            "selected": 0, "horizon_seconds": [.5*i for i in range(1, 9)],
            "history_timestamp_s": [t-1.5, t-1., t-.5, t],
            "history_speed_mps": [3., 3., 3., 3.],
            "speed_timestamp_s": [t-1.52, t-1.02, t-.52, t-.02]}


class DelayedReferenceTests(unittest.TestCase):
    def test_pending_does_not_open_reference_and_rejects_invalid_indices(self):
        with patch.object(Path, "read_bytes", side_effect=AssertionError("early label read")):
            out = gt.trajectory_reference("/nonexistent", 20, 99)
            self.assertEqual(out["status"], "pending")
            self.assertEqual(out["ready_after_frame_index"], 100)
            self.assertFalse(out["reference_files_read"])
        for anchor, reached in [(True, 100), (-1, 100), (20, 19), (20., 100), (20, 100.)]:
            with self.subTest(anchor=anchor, reached=reached), self.assertRaises(gt.ReferenceError):
                gt.trajectory_reference("/nonexistent", anchor, reached)

    def test_native_indices_rotation_independent_quaternion_formula_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            arrays = fixture(directory)
            actual = gt.trajectory_reference(directory, 20, 100)
            self.assertEqual(actual["status"], "ready")
            self.assertEqual(actual["future_frame_indices"], list(range(30, 101, 10)))
            delta = arrays[gt.RAW_FILES[1]][30:101:10] - arrays[gt.RAW_FILES[1]][20]
            q = arrays[gt.RAW_FILES[2]][20]
            # Independent q_conjugate * vector * q identity (no matrix formula).
            u = -q[1:]; w = q[0]
            inverse_rotated = delta + 2*np.cross(u, np.cross(u, delta)+w*delta)
            expected = inverse_rotated[:, :2] * [1, -1]
            np.testing.assert_allclose(actual["target_xy_m"], expected, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(actual["actual_offsets_s"], gt.NOMINAL_OFFSETS, atol=1e-12)
            self.assertEqual(actual["timestamp_s"], arrays[gt.RAW_FILES[0]][20])
            for name in gt.RAW_FILES:
                self.assertEqual(actual["raw_sha256"][name], hashlib.sha256((Path(directory)/name).read_bytes()).hexdigest())
            self.assertEqual(actual["coordinate"], gt.COORDINATE)
            self.assertIn("not independent", actual["reference_kind"])
            # The equivalent -q orientation must not change the targets.
            save_array(directory, gt.RAW_FILES[2], -arrays[gt.RAW_FILES[2]])
            flipped = gt.trajectory_reference(directory, 20, 100)
            np.testing.assert_array_equal(flipped["target_xy_m"], actual["target_xy_m"])

    def test_gap_horizon_alignment_bounds_and_invalid_poses_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for bad in ("gap", "drift", "quaternion", "position", "shape", "bounds"):
                arrays = fixture(directory, dt=.0504 if bad == "drift" else .05)
                if bad == "gap":
                    arrays[gt.RAW_FILES[0]][50] += .04
                    save_array(directory, gt.RAW_FILES[0], arrays[gt.RAW_FILES[0]])
                if bad == "quaternion":
                    arrays[gt.RAW_FILES[2]][50] = 0.
                    save_array(directory, gt.RAW_FILES[2], arrays[gt.RAW_FILES[2]])
                if bad == "position":
                    arrays[gt.RAW_FILES[1]][100, 0] = np.nan
                    save_array(directory, gt.RAW_FILES[1], arrays[gt.RAW_FILES[1]])
                if bad == "shape": save_array(directory, gt.RAW_FILES[1], arrays[gt.RAW_FILES[1]][:-1])
                with self.subTest(bad=bad), self.assertRaises(gt.ReferenceError):
                    gt.trajectory_reference(directory, 20, 120 if bad == "bounds" else 100)

    def test_top1_keeps_model_decision_oracle_separate_and_two_baseline_clocks(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture(directory, dt=.0501)
            ref = gt.trajectory_reference(directory, 20, 100)
            driver = driver_for(ref)
            score = gt.score_trajectories(driver, ref, 3.)
            self.assertAlmostEqual(score["top1_ADE_m"], 5.)
            self.assertAlmostEqual(score["top1_FDE_m"], 5.)
            self.assertEqual(score["selected"], 0)
            self.assertEqual(score["oracle"]["minADE_index"], 1)
            self.assertEqual(score["oracle"]["minADE_m"], 0.)
            target = np.asarray(ref["target_xy_m"])
            for offsets, prefix in [(gt.NOMINAL_OFFSETS, "CAN_CV"), (np.asarray(ref["actual_offsets_s"]), "CAN_CV_actual_dt")]:
                error = np.hypot(3*offsets-target[:, 0], target[:, 1])
                self.assertAlmostEqual(score[prefix+"_ADE_m"], error.mean())
                self.assertAlmostEqual(score[prefix+"_FDE_m"], error[-1])
            self.assertNotEqual(score["CAN_CV_ADE_m"], score["CAN_CV_actual_dt_ADE_m"])

    def test_anchor_horizon_selection_and_speed_mismatch_are_explicit_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture(directory)
            ref = gt.trajectory_reference(directory, 20, 100)
            driver = driver_for(ref)
            cases = [({"selected": 1}, {}, 3.),
                     ({"history_timestamp_s": [999.5, 1000., 1000.5, 1001.01]}, {}, 3.),
                     ({"horizon_seconds": [i*.1 for i in range(1, 9)]}, {}, 3.),
                     ({}, {"status": "pending"}, 3.),
                     ({}, {"actual_offsets_s": [.5]*8}, 3.),
                     ({}, {"coordinate": "vehicle center"}, 3.),
                     ({"speed_timestamp_s": [999., 1000., 1000.5, 1001.01]}, {}, 3.),
                     ({}, {}, 4.), ({}, {}, float("nan")), ({}, {}, True)]
            for dchange, rchange, speed in cases:
                with self.subTest(dchange=dchange, rchange=rchange, speed=speed), self.assertRaises(gt.ReferenceError):
                    gt.score_trajectories(driver | dchange, ref | rchange, speed)
            untouched = deepcopy(driver)
            gt.score_trajectories(driver, ref, 3.)
            self.assertEqual(driver, untouched)


if __name__ == "__main__": unittest.main()
