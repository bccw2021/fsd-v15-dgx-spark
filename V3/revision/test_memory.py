"""CPU checks for the causal memory read, including a real road-window exercise."""
import json
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .memory import _blend, _project, retrieve


class MemoryChecks(unittest.TestCase):
    def test_near_far_and_turn_geometry(self):
        # A point 1 px to the right of centre at 4 m projects closer to
        # centre in the old camera 2 m behind. A point at infinity does not.
        k = torch.tensor([[10., 0., 2.], [0., 10., 1.], [0., 0., 1.]])
        inv = torch.zeros(3, 5)
        inv[1, 3] = .25
        grid, a, tz = _project(k, inv, torch.tensor([2.]), torch.zeros(1, 1, 2), 1)
        u = (grid[0, 0, :, 3, 0] + 1) * 2.5 - .5
        torch.testing.assert_close(u, torch.tensor([3., 2. + 4 / 6., 3.]))
        self.assertAlmostEqual(float(a[0, 0, 1, 3] * 4 + tz[0, 0, 0, 0]), 6.)
        right = torch.tensor([[[1., 0.]]])
        grid, _, _ = _project(k, inv, torch.zeros(1), right, 1)
        self.assertAlmostEqual(float((grid[0, 0, 1, 2, 0] + 1) * 2.5 - .5), 3.)

    def test_anchor_dominates(self):
        weights = _blend(torch.tensor([[0., .2, .8], [0., .1, .4], [0., .3, .7]]))
        self.assertTrue((weights >= 0).all())
        self.assertTrue((weights.sum(0) <= .500001).all())
        self.assertEqual(float(weights[:, 0].sum()), 0.)

    def test_reject_gaps_and_missing_speed(self):
        for times, speeds in (([0., .1, .3, .4], [3.] * 4),
                              ([0., .1, .2, .3], [3., 3., np.nan, 3.])):
            with self.assertRaises(ValueError):
                retrieve(SimpleNamespace(history_times_s=times, history_speed_mps=speeds))

    @unittest.skipUnless(find_spec("timm") and find_spec("safetensors"), "Requires the Spark depth environment")
    def test_real_observations_only(self):
        from V3.drive import Drive
        shot = Drive("cpu").predict("curve-04")
        # Deliberately omit the driver, poses and every future-facing field.
        fields = ("feature", "history_feature", "history_depth_m", "history_wide_rgb",
                  "history_speed_mps", "history_times_s", "K")
        obs = SimpleNamespace(**{name: getattr(shot, name) for name in fields})
        original = obs.feature.clone()
        f, d, w, info = retrieve(obs)
        self.assertTrue(torch.equal(original, shot.feature))
        self.assertEqual(f.shape, shot.feature.shape)
        self.assertTrue(torch.isfinite(f).all() and (d > 0).all())
        self.assertTrue(torch.isinf(d[~torch.isfinite(shot.depth_m)]).all())
        np.testing.assert_array_equal(w[:, 192:640], shot.rgb)
        self.assertLessEqual(np.abs(w.astype(float) - shot.wide_rgb).max(), 2)
        self.assertGreater(info["feature_delta_rms"], 0.)
        self.assertGreater(info["depth_delta_m"], 0.)
        self.assertGreater(info["rgb_delta_mae"], 0.)
        self.assertEqual(len(info["history"]), 3)
        for entry in info["history"]:
            self.assertGreater(entry["feature_weight"], 0.)
            self.assertGreater(entry["depth_weight"], 0.)
        json.dumps(info, allow_nan=False)
        # With all three old depth maps unavailable, no history point can
        # pass depth agreement. Do not propagate NaNs into features or RGB.
        obs.history_depth_m = shot.history_depth_m.clone()
        obs.history_depth_m[:3] = torch.nan
        obs.history_depth_m[-1, :3, :3] = 0.
        f2, d2, _, info2 = retrieve(obs)
        self.assertTrue(torch.equal(f2, original))
        self.assertTrue(torch.isinf(d2[:3, :3]).all() and (d2 > 0).all())
        self.assertEqual(info2["depth_delta_m"], 0.)
        json.dumps(info2, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
