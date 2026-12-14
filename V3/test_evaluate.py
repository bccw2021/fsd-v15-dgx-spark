"""Host CPU checks using real archived videos. Run python3 -B -m unittest V3.test_evaluate."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import evaluate as e


class InputChecks(unittest.TestCase):
    def test_partial_replay_rejected_before_labels(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "1 to 47"):
                e.snapshot(root)
            (root / "tr2").mkdir()
            with self.assertRaisesRegex(ValueError, "incomplete replay"):
                e.evaluate(root)


@unittest.skipUnless((e.I / "gpu.json").is_file(), "Requires Spark's V2 archives")
class ArchivedControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior = e.read(e.JOINT / "score.json")
        cls.records = {w["key"]: w for g in ("original", "curves") for w in prior[g]["windows"]}

    def test_all_driving_metrics_against_v2(self):
        self.assertEqual(len(self.records), 47)
        self.assertEqual(len({w["route"] for w in self.records.values()}), 24)
        for key, w in self.records.items():
            with self.subTest(key=key):
                d = e.read(e.I / "cases" / key / "driver.json")
                e.check_driver(d, d)
                v = e.driving(d, w["reference"], w["recorded"], w["speed_mps"])
                metrics = v["trajectory"]
                np.testing.assert_allclose(v["top1_errors_m"], w["reference"]["errors_m"], rtol=0, atol=1e-8)
                for prefix, field in (("top1", "trajectory"), ("baseline", "trajectory"), ("oracle_min", "oracle")):
                    for m in ("ADE", "FDE"):
                        actual = metrics[prefix + ("" if field == "oracle" else "_") + m + "_m"]
                        name = ("baseline_" if prefix == "baseline" else "") + m.lower() + "_m"
                        self.assertAlmostEqual(actual, w[field]["driver_joint"][name], places=8)
                for metric, field in (("xy_m", "xy_error_m"), ("yaw_deg", "abs_yaw_error_deg")):
                    errors = w["cameras"]["driver_joint"][field]
                    self.assertAlmostEqual(v["camera"][metric], np.mean(errors), places=8)
                    self.assertAlmostEqual(v["camera"]["last_" + metric], errors[-1], places=8)
                if key == "curve-06":
                    self.assertEqual((v["selected"], v["minADE_index"], v["minFDE_index"]), (2, 0, 1))
                    self.assertGreater(metrics["oracle_FDE_at_minADE_m"], metrics["oracle_minFDE_m"])

    def test_driver_rejects_wrong_selection_or_time(self):
        d = e.read(e.I / "cases/curve-06/driver.json")
        for field, value in (("selected", 0), ("seed", 1), ("history_ids", d["history_ids"] + [9999])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                e.check_driver(dict(d, **{field: value}), d)
        changed = deepcopy(d)
        changed["camera"]["yaw_right_deg"][5] += 1
        with self.assertRaisesRegex(ValueError, "camera"):
            e.check_driver(changed, d)

    def test_cpu_archive_replay(self):
        # Substitute I only in a temporary fixture. Swap frame zero for the raw
        # cutoff to prove reconstruction quality cannot change the future scores.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for key in ("tr2", "curve-06"):
                p = root / key
                p.mkdir()
                original = e.I / "cases" / key
                shutil.copyfile(original / "driver.json", p / "driver.json")
                rgb = e.pixels(original / "rgb.npy")
                anchor = e.pixels(e.JOINT / "truth" / (key + ".npy"))[0]
                self.assertFalse(np.array_equal(rgb[0], anchor))
                rgb[0] = anchor
                np.save(p / "rgb.npy", rgb)
                np.save(p / "input.npy", anchor)
                meta = dict(key=key, seed=17, seconds=e.read(original / "result.json")["seconds"],
                            input_sha256=hashlib.sha256(anchor.tobytes()).hexdigest(),
                            rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
                (p / "result.json").write_text(json.dumps(meta))
                for field in ("input_sha256", "rgb_sha256"):
                    with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                        e.checked_rgb(p, {**meta, field: "wrong"})
            out = e.evaluate(root)
            json.dumps(out, allow_nan=False)
            self.assertFalse((root / "scores.json").exists())
        self.assertEqual((out["n_windows"], out["n_routes"], out["future_frames"]), (2, 2, 16))
        self.assertEqual([g["n_windows"] for g in out["groups"].values()], [1, 1])
        self.assertFalse(any(out["mismatch_keys"].values()))
        for w in out["windows"]:
            self.assertEqual(w["images"]["V3"], w["images"]["I"])
            self.assertEqual(len(w["images"]["V3"]["frames"]), 8)
            self.assertEqual(w["driving"]["V3"], w["driving"]["I"])
            repeat = self.records[w["key"]]["images"]["repeat"]["mean"]
            for metric, value in repeat.items():
                self.assertAlmostEqual(w["images"]["repeat"]["mean"][metric], value, places=6)

        # Counting the first window twice must not change the route mean.
        a, b = out["windows"]
        group = e.summarize([a, a, b])
        self.assertEqual(group["route_mean"], out["route_mean"])
        self.assertNotEqual(group["window_mean"], group["route_mean"])
        a["flow"]["V3"]["angles_deg"] = None
        a["stats"]["V3"] = e.tracking(a["flow"]["V3"], [], [])
        group = e.summarize([a])
        self.assertEqual(group["motion"]["failed_keys"]["V3"], [a["key"]])
        self.assertIsNone(group["motion"]["route_mean"])
        self.assertEqual(group["future_frames"], 8)
        self.assertIsNotNone(group["route_mean"]["images"]["V3"])


if __name__ == "__main__":
    unittest.main()
