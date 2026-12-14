"""CPU regression checks. In the Spark image run .venvs/depth/bin/python -B -m unittest V3.test_drive."""
import hashlib
from importlib.util import find_spec
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import drive


class GeometryTests(unittest.TestCase):
    def test_metre_conversion_and_scale_rejection(self):
        # A left turn in driver coordinates has negative OpenCV x.
        poses = np.tile(np.eye(4), (9, 1, 1))
        poses[1:, :3, 3] = [-0.02, 0., 0.05]
        camera = dict(units_per_metre=.01, xy_m=[[0., 0.]] + [[5., 2.]] * 8)
        out = drive._metric_poses(poses, camera)
        np.testing.assert_array_equal(out[-1, :3, 3], [-2., 0., 5.])
        np.testing.assert_array_equal(poses[-1, :3, 3], [-.02, 0., .05])
        for scale in (0, -1, np.inf, 1):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                drive._metric_poses(poses, dict(camera, units_per_metre=scale))


@unittest.skipUnless(drive.WIDE.is_dir(), "Requires local V2 replay archives")
class ReplayTests(unittest.TestCase):
    def test_all_observations_and_frozen_joint_poses(self):
        # Use archived RoadNavDP candidates only in this test. Re-run the
        # actual joint readout and compare to all four V2 camera variants.
        cases = drive.replay_cases()
        self.assertEqual(len(cases), 47)
        self.assertEqual(len({r["key"] for r in cases}), 47)
        self.assertEqual(sum(r["key"].startswith("curve-") for r in cases), 24)
        runs = drive.ROOT / "runs"
        controls = [runs / f"v2-camera-{name}-20261213" / subdir / "cases"
                    for name, subdir in (("wide", ""), ("parallax", ""), ("h", "final"), ("i", "final"))]
        stopped = 0
        for row in cases:
            key = row["key"]
            with self.subTest(key=key):
                obs, hist, wide = drive._observed(row["source"])
                self.assertEqual(hist.key, key)
                self.assertEqual(hashlib.sha256(wide).hexdigest(), row["rgb_sha256"])
                np.testing.assert_array_equal(wide[:, :, 192:640], obs["rgb"][-4:])
                self.assertEqual(hist.ids[-4:], row["ids"])
                self.assertEqual(hist.ids[-1], row["anchor"])
                reference = json.loads((controls[0] / key / "driver.json").read_text())
                prior = dict(reference)
                joint = prior.pop("joint")
                prior["trajectories"] = joint["base_trajectories"]
                pred, poses = drive.joint_prediction(prior, obs)
                expected = np.load(controls[0] / key / "poses.npy")
                for directory in controls:
                    p = directory / key
                    frozen = json.loads((p / "driver.json").read_text())
                    for field in ("scores", "selected", "trajectories", "heading", "camera", "joint"):
                        self.assertEqual(reference[field], frozen[field], (directory, field))
                    np.testing.assert_array_equal(expected, np.load(p / "poses.npy"))
                # FP32 arithmetic differs slightly between host and NGC builds.
                for field in ("scores", "selected"):
                    self.assertEqual(pred[field], reference[field])
                for field in ("checkpoint_sha256", "input_sha256", "mount_id"):
                    self.assertEqual(pred["joint"][field], joint[field])
                np.testing.assert_allclose(pred["trajectories"], reference["trajectories"], atol=1e-5)
                np.testing.assert_allclose(poses, expected, atol=1e-7)
                camera = pred["camera"]
                metric = drive._metric_poses(poses, camera)
                np.testing.assert_allclose(np.degrees(np.arctan2(metric[:, 0, 2], metric[:, 2, 2])),
                                           camera["yaw_right_deg"], atol=1e-9)
                np.testing.assert_allclose(metric[5, [2, 0], 3] * [1, -1],
                                           pred["trajectories"][pred["selected"]][0])
                if camera["stationary_hold"]:
                    stopped += 1
                    np.testing.assert_array_equal(metric, np.tile(np.eye(4), (9, 1, 1)))
        self.assertEqual(stopped, 8)

    def test_causal_alignment_is_required(self):
        obs = drive.observations("day")
        for field in ("ids", "times", "speeds", "K", "rgb"):
            altered = obs[field].copy()
            altered.flat[-1] = 1 if altered.flat[-1] == 0 else 0
            with self.subTest(field=field), patch.object(drive, "observations",
                                                        return_value={**obs, field: altered}):
                with self.assertRaises(ValueError):
                    drive._observed("day")
        with self.assertRaises(ValueError):
            drive._observed("nuscenes")
        with patch.object(drive, "sha", return_value="unexpected"), self.assertRaises(ValueError):
            drive._observed("tr2")

    @unittest.skipUnless(find_spec("timm") and find_spec("safetensors"), "Requires the Spark depth environment")
    def test_real_cpu_cutoff(self):
        engine = drive.Drive("cpu")
        with patch.object(engine.driver, "predict", wraps=engine.driver.predict) as predict:
            shot = engine.predict("curve-04")
        endpoints = predict.call_args.args[0]
        self.assertEqual(len(endpoints), 4)
        self.assertTrue(all(t.stride() == shot.feature.stride() for t in endpoints))
        self.assertEqual(endpoints[-1].data_ptr(), shot.feature.data_ptr())
        self.assertEqual(shot.history_feature.shape, (4, 384, 16, 28))
        self.assertTrue(torch.isfinite(shot.history_feature).all())
        self.assertEqual(shot.history_depth_m.shape, (4, 256, 448))
        self.assertTrue((shot.depth_m > 0).all() and torch.isfinite(shot.depth_m).any())
        self.assertEqual(shot.wide_K[0, 2] - shot.K[0, 2], 192)
        np.testing.assert_array_equal(shot.rgb, shot.wide_rgb[:, 192:640])
        pred = shot.driver
        self.assertEqual(pred["shared"]["endpoint_calls"], [4, 8, 12, 16])
        self.assertEqual(pred["selected"], int(np.argmax(pred["scores"])))
        self.assertEqual(np.shape(pred["trajectories"]), (3, 8, 2))
        self.assertEqual(pred["history_timestamp_s"][-1], shot.history_times_s[-1])
        self.assertEqual(pred["history_speed_mps"][-1], shot.history_speed_mps[-1])
        self.assertEqual(shot.poses_m.shape, (9, 4, 4))
        self.assertFalse({"miniworld", "V2.model", "V2.atlas_views.runtime"} & sys.modules.keys())


if __name__ == "__main__":
    unittest.main()
