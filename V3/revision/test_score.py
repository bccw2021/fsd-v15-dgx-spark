"""CPU-only tests. Temporary copies exercise scoring, never produce forecast evidence."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import score as s


def prior_fixture(root, keys):
    """Run an exact-control replay by labelling local copies as an arm in a temporary tree."""
    for key in keys:
        folder = root / key
        folder.mkdir()
        for name in ("input.npy", "rgb.npy", "driver.json", "K.npy"):
            shutil.copyfile(s.PRIOR / key / name, folder / name)
        meta = s.read(s.PRIOR / key / "result.json")
        # Test-only metadata. Image scores must depend on pixels alone.
        meta["trace"].update(variant="memory", method={"steps": 4},
                             source_c2w_m=meta["trace"]["target_c2w_m"])
        meta["checkpoint"] = "onpolicy_epoch_5.safetensors"
        (folder / "result.json").write_text(json.dumps(meta))


@unittest.skipUnless((s.PRIOR / "scores.json").is_file(), "Requires frozen V3 forecasts")
class RevisionScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior = s.read(s.PRIOR / "scores.json")
        cls.K = cls.prior["protocol"]["K"]

    def test_mask_orientation_and_empty_region(self):
        self.assertFalse(s.edge_mask(self.K, 0).any())
        right = s.edge_mask(self.K, 10)
        self.assertTrue(right[-1] and not right[0])
        np.testing.assert_array_equal(right[::-1], s.edge_mask(self.K, -10))
        self.assertTrue(s.edge_mask(self.K, 39).all())
        recorded = s.pixels(s.e.JOINT / "truth/tr2.npy")
        result = s.edges({"real": recorded}, recorded, self.K, [0.] * 8)
        self.assertIsNone(result["mean"])
        self.assertTrue(all(f["mae"] is None for f in result["frames"]))

    def test_paired_archive(self):
        keys = ["curve-01", "curve-04", "tr2"]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prior_fixture(root, keys)
            out = s.evaluate(root, "memory")
            self.assertFalse((root / "metrics.json").exists())
            json.dumps(out, allow_nan=False)
            self.assertEqual(out["driver_matches_V3"], len(keys))
            for w in out["windows"]:
                for field in ("images", "stats", "flow", "seconds", "stages_s"):
                    self.assertEqual(w[field]["V3"], w[field]["memory"])
                self.assertEqual(w["images"]["V3"]["frames"][-1]["lpips"], w["images"]["V3"]["mean"]["last_lpips"])
            curves = out["groups"]["curves"]
            self.assertEqual(curves["motion"]["failed_keys"]["memory"], ["curve-01"])
            self.assertEqual(curves["motion"]["valid_windows"], 1)
            self.assertEqual(curves["future_frames"], 16)
            self.assertIsNone(out["gates"]["vs_V3"]["passed"])
            self.assertFalse(out["gates"]["vs_V3"]["lpips"])
            self.assertTrue(out["gates"]["vs_V3"]["coverage"])

            first = out["windows"][0]
            p = root / first["key"]
            original = s.read(p / "result.json")
            for field in ("clip_sha256", "variant", "noise_sha256", "target_c2w_m"):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    copy = deepcopy(original)
                    copy["trace"][field] = "changed"
                    (p / "result.json").write_text(json.dumps(copy))
                    s.check_case(p, "memory", first, self.K)
            bad_driver = s.read(p / "driver.json")
            bad_driver["trajectories"][1][7][0] += 0.1
            (p / "driver.json").write_text(json.dumps(bad_driver))
            original["driver_sha256"] = s.sha(p / "driver.json")
            (p / "result.json").write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "trajectories"):
                s.check_case(p, "memory", first, self.K)

    def test_equal_counts_cannot_hide_lost_tracks(self):
        rows = [deepcopy(w) for w in self.prior["windows"] if w["key"].startswith("curve-")]
        for w in rows:
            for field in ("stats", "flow"):
                w[field]["memory"] = w[field]["V3"]
        paired = s.motion_summary(rows, ("memory", *s.CONTROLS))
        self.assertEqual(paired["valid_windows"], 22)
        self.assertEqual(paired["route_mean"]["V3"], self.prior["groups"]["curves"]["motion"]["route_mean"]["V3"])
        selected = {w["key"]: w for w in rows}
        for field in ("stats", "flow"):
            selected["curve-01"][field]["memory"] = selected["curve-01"][field]["I"]
            selected["curve-04"][field]["memory"] = selected["curve-01"][field]["V3"]
        motion = s.motion_summary(rows, ("memory", *s.CONTROLS))
        curves = deepcopy(self.prior["groups"]["curves"])
        curves["motion"] = motion
        images = curves["route_mean"]["images"]
        images["memory"] = images["I"]
        outcome = s.gates(curves, "memory")
        self.assertTrue(outcome["eligible"])
        self.assertTrue(outcome["coverage"]["count_at_least_v3"])
        self.assertEqual(outcome["coverage"]["lost_keys"], ["curve-04"])
        self.assertEqual(outcome["coverage"]["recovered_keys"], ["curve-01"])
        self.assertFalse(outcome["vs_V3"]["coverage"])
        self.assertFalse(outcome["vs_V3"]["passed"])


if __name__ == "__main__":
    unittest.main()
