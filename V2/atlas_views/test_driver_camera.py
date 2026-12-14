"""CPU geometry checks only. The artificial paths do not measure driving quality."""
import copy
import json
import unittest

import numpy as np

from .driver_camera import FRAME, driver_poses
from .geometry import path, pose16


def prediction(first=(5., 0.), second=(10., 0.), speed=10.):
    points = np.zeros((3, 8, 2))
    points[1, :2] = first, second
    return dict(trajectories=points.tolist(), scores=[-.2, .6, .1], selected=1,
                horizon_seconds=(np.arange(1, 9) / 2).tolist(), frame=FRAME,
                history_speed_mps=[speed] * 4)


class DriverCamera(unittest.TestCase):
    def test_regular_speed_agrees_with_existing_straight(self):
        poses, meta = driver_poses(prediction())
        self.assertEqual(poses.dtype, np.float64)
        np.testing.assert_allclose(poses, path("straight", 9, speed_mps=10.), atol=1e-14)
        np.testing.assert_array_equal(poses[0], np.eye(4))
        self.assertEqual(meta["times_s"], [0., .1, .2, .3, .4, .5, .6, .7, .8])
        self.assertEqual(meta["selected"], 1)
        self.assertFalse(meta["stationary_hold"])
        json.dumps(meta, allow_nan=False)

    def test_top1_and_bracketing_points_only(self):
        d = prediction((3., 1.), (8., 1.5))
        poses, meta = driver_poses(d)
        np.testing.assert_allclose(meta["xy_m"][5], [3, 1])
        np.testing.assert_allclose(meta["xy_m"][8], [6, 1.3])
        np.testing.assert_allclose(poses[8, :3, 3], [-.013, 0., .06])
        d["trajectories"][0][0] = [3., -1.]
        d["trajectories"][1][2:] = [[10., 2.]] * 6
        d["reference"] = [[-10., -10.]] * 8
        np.testing.assert_array_equal(driver_poses(d)[0], poses)
        d.update(scores=[.9, .1, .9], selected=0)
        self.assertEqual(driver_poses(d)[1]["xy_m"][5], [3., -1.])

    def test_yaw_sign_and_projection(self):
        K = np.array([[250., 0., 224.], [0., 250., 128.], [0., 0., 1.]])
        for sign in (1, -1):
            poses, meta = driver_poses(prediction((4., sign * 3.), (8., sign * 6.)))
            rot = poses[:, :3, :3]
            np.testing.assert_allclose(np.linalg.det(rot), 1.)
            np.testing.assert_allclose(rot.transpose(0, 2, 1) @ rot,
                                       np.tile(np.eye(3), (9, 1, 1)), atol=1e-14)
            # A 3-4-5 triangle gives a known unit direction in the cutoff frame.
            np.testing.assert_allclose(rot[-1, :, 2], [-.6 * sign, 0., .8])
            self.assertAlmostEqual(meta["yaw_right_deg"][1], -sign * 36.8698976458 * .4)
            self.assertAlmostEqual(meta["yaw_right_deg"][-1], -sign * 36.8698976458)
            # A landmark on that direction projects back to the camera centre.
            w2c = pose16(poses, K)[-1, 4:].reshape(3, 4)
            projected = w2c @ np.array([-.3 * sign, 0., .4, 1.])
            np.testing.assert_allclose(projected, [0., 0., .42], atol=2e-7)
            # A landmark initially straight ahead moves right on a left turn.
            self.assertGreater(sign * (w2c @ np.array([0., 0., .4, 1.]))[0], 0.)

    def test_hold_only_small_drift_and_preserve_raw_prediction(self):
        d = prediction((-.15, -.1), (.3, .4), speed=.1)
        snapshot = copy.deepcopy(d)
        poses, meta = driver_poses(d)
        self.assertTrue(meta["stationary_hold"])
        self.assertEqual(meta["raw_selected_xy_m"], snapshot["trajectories"][1])
        np.testing.assert_array_equal(poses, np.tile(np.eye(4), (9, 1, 1)))
        self.assertEqual(poses.tobytes(), np.tile(np.eye(4), (9, 1, 1)).tobytes())
        self.assertEqual(d, snapshot)
        for speed, end in [(.11, .3), (0., .51)]:
            poses, meta = driver_poses(prediction((.1, 0.), (end, 0.), speed=speed))
            self.assertFalse(meta["stationary_hold"])
            self.assertGreater(poses[-1, 2, 3], 0.)

    def test_zero_or_reverse_motion_cannot_flip_attitude(self):
        poses, meta = driver_poses(prediction((.01, .02), (-.03, .02), speed=.2))
        self.assertEqual(meta["heading_held_by_interval"], [True, True])
        np.testing.assert_array_equal(poses[:, :3, :3], np.tile(np.eye(3), (9, 1, 1)))
        _, meta = driver_poses(prediction((2., .1), (2., .1)))
        self.assertEqual(meta["heading_held_by_interval"], [False, True])
        self.assertEqual(meta["yaw_right_deg"][-1], meta["yaw_right_deg"][3])

    def test_invalid_input_fails_instead_of_switching_trajectory(self):
        for n in (0, 8, 9., 10, 61, 121):
            with self.assertRaises(ValueError):
                driver_poses(prediction(), n)
        for bad in ({"frame": "vehicle"}, {"selected": 0}, {"selected": True},
                    {"selected": -2}, {"scores": [0., np.nan, 1.]},
                    {"trajectories": []}, {"horizon_seconds": [0.] * 8},
                    {"history_speed_mps": [-1.] * 4}, {"history_speed_mps": [72.] * 4},
                    prediction((np.nan, 0.)), prediction((36., 0.))):
            with self.subTest(fields=bad), self.assertRaises(ValueError):
                driver_poses({**prediction(), **bad})
        for key in prediction():
            d = prediction()
            del d[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                driver_poses(d)
