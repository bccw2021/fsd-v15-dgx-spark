"""CPU regressions using the saved rotate and exact replays. No prediction files are changed."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from . import score, verify


class ScoreTest(unittest.TestCase):
    key = "curve-01"

    @classmethod
    def setUpClass(cls):
        cls.path = score.RUN / "exact" / cls.key
        cls.saved = score.read(cls.path / "result.json")
        cls.control = score.read(score.OBJECT / cls.key / "result.json")
        cls.original = cls.control["trace"]["shared"]["retrieval"]["tracking"]
        cls.K = score.read(score.OBJECT / "metrics.json")["protocol"]["K"]
        cls.driver = score.read(cls.path / "driver.json")
        cls.row = dict(key=cls.key, cutoff=cls.driver["cutoff_frame"], route=cls.saved["route"])

    def test_recorded_and_variable_schedules(self):
        from V3.vendor.flow_match import FlowMatchScheduler
        sched = FlowMatchScheduler(shift=5, sigma_min=0., extra_one_step=True)
        meta = deepcopy(self.saved)
        trace = meta["trace"]
        trace["variant"] = "variable"
        row = dict(key=self.key, method=trace["method"])
        for n in (2, 3, 4):
            sched.set_timesteps(n, shift=5)
            trace["method"].update(steps=n, times=sched.timesteps.tolist())
            score.check_method(meta, "variable", n)
            verify.check_schedule(row, meta, dict(steps={self.key: n}))
            with self.assertRaises(ValueError):
                score.check_method(meta, "variable", 3 if n == 2 else 2)
            with self.assertRaises(ValueError):
                verify.check_schedule(row, meta, dict(steps=2 if n == 3 else 3))

    def test_reject_wrong_policy_or_cache(self):
        for field, altered in (("steps", 3), ("times", [1000]*4), ("static_modules", 180),
                               ("cache_scope", "other"), ("rotation", "cached"), ("blocks", 29),
                               ("rotation_bytes", 0)):
            meta = deepcopy(self.saved)
            meta["trace"]["method"][field] = altered
            with self.subTest(field=field), self.assertRaises(ValueError):
                score.check_method(meta, "exact", 4)
        meta = deepcopy(self.saved)
        meta["checkpoint"] = "meanflow_epoch_20.safetensors"
        with self.assertRaises(ValueError):
            score.check_method(meta, "exact", 4)

    def test_history_preprocessing_is_counted_once(self):
        track = deepcopy(self.saved["trace"]["shared"]["retrieval"]["tracking"])
        score.check_detection(self.saved, self.row, track, self.original, {})
        self.assertGreater(track["seconds"], self.original["seconds"])
        for field, wrong in (("file", "../ids.json"), ("tracks", -1), ("sha256", ""), ("seconds", 0)):
            bad = deepcopy(track)
            bad["identity"][field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                score.check_detection(self.saved, self.row, bad, self.original, {})
        track["seconds"] = track["identity"]["seconds"] = self.original["seconds"]
        with self.assertRaisesRegex(ValueError, "history timing"):
            score.check_detection(self.saved, self.row, track, self.original, {})

    def test_rotate_uses_only_cutoff_detection(self):
        r = score.read(score.RUN / "rotate" / self.key / "result.json")
        track = r["trace"]["shared"]["retrieval"]["tracking"]
        score.check_detection(r, self.row, track, self.original, {})
        self.assertEqual(track, self.original)
        track["seconds"] += .001
        with self.assertRaises(ValueError):
            score.check_detection(r, self.row, track, self.original, {})

    def test_identity_history_has_no_future_or_duplicate(self):
        track = deepcopy(self.saved["trace"]["shared"]["retrieval"]["tracking"])
        row = dict(self.row, tracking_input=track)
        verify.check_identity(row)
        props = track["proposals"]
        props.append(props[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify.check_identity(row)
        props.pop()
        props[0]["memory"]["history"][0]["frame"] = row["cutoff"] + 2
        with self.assertRaisesRegex(ValueError, "history"):
            verify.check_identity(row)

    def test_no_changed_camera_noise_or_driver(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            folder = Path(tmp)
            for name in ("input.npy", "K.npy", "rgb.npy"):
                (folder / name).symlink_to(self.path / name)
            for field in ("valid", "noise_sha256", "target_c2w_m", "driver"):
                meta = deepcopy(self.saved)
                driver = deepcopy(self.driver)
                if field == "driver":
                    driver["scores"][driver["selected"]] += .125
                elif field != "valid":
                    meta["trace"][field] = None
                (folder / "driver.json").write_text(json.dumps(driver))
                meta["driver_sha256"] = score.sha(folder / "driver.json")
                (folder / "result.json").write_text(json.dumps(meta))
                if field == "valid":
                    score.check_case(folder, self.row, self.K)
                else:
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        score.check_case(folder, self.row, self.K)

    def test_partial_never_accepts(self):
        data = score.read(score.OBJECT / "metrics.json")
        report = score.read(score.OBJECT_SCORES)
        data["partial"] = True
        report["references"]["object"] = dict(large_right=report["groups"]["large_right"])
        score.verdicts(data, report)
        self.assertIsNone(data["strict_vs_object"]["passed"])
        self.assertIsNone(data["speed_vs_object"]["passed"])
        self.assertTrue(all(d == dict(eligible=False, passed=None) for d in data["acceptance"].values()))
        for name in ("object", "sensor", "guard", "vehicles", "../rotate"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                score.arm_path(name)


if __name__ == "__main__":
    unittest.main()
