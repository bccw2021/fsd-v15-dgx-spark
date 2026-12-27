"""CPU tests use the sealed development outputs read-only. No new inference here."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import score, identity, verify


class ReplayContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = score.stable()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "candidate"
        self.root.mkdir()
        override = patch.object(score, "RUN", self.root.parent)
        override.start()
        self.addCleanup(override.stop)
        filename = "V3/reentry/predict.py"
        self.code = dict(self.base["inference"]["code"])
        self.code[filename] = score.sha(score.e.ROOT / filename)
        for key in self.base["active"]:
            self.fixture(key)

    def fixture(self, key):
        path = self.root / key
        path.mkdir()
        for source in (score.STABLE / key).iterdir():
            if source.name == "result.json":
                body = score.read(source)
                body["code"] = self.code
                body["trace"]["variant"] = self.root.name
                (path / source.name).write_text(json.dumps(body))
            else:
                (path / source.name).symlink_to(source)

    def test_paths_and_preview(self):
        files, _ = score.scope(self.root, True, self.base)
        self.assertEqual(set(files), set(self.base["active"]))
        self.assertEqual(len(files), 7)
        self.assertTrue(set(score.paths("candidate", True)).isdisjoint(score.paths("candidate", False)))
        for reserved in ("stable", "smooth", "daylight", "../stable", "identity", "object", "vehicles", "ids"):
            with self.subTest(reserved=reserved), self.assertRaises(ValueError):
                score.paths(reserved, True)
        with self.assertRaisesRegex(ValueError, "47 fixed"):
            score.scope(self.root, False, self.base)
        (self.root / "curve-01").rename(self.root / ".pending-1")
        with self.assertRaisesRegex(ValueError, "7 fixed"):
            score.scope(self.root, True, self.base)

    def test_mixed_candidates_rejected(self):
        path = self.root / "curve-07/result.json"
        original = score.read(path)
        for name in ("weight", "sampler", "seed", "code"):
            body = deepcopy(original)
            if name == "weight":
                body["tuning"]["track_sha"] = "changed"
            if name == "sampler":
                body["trace"]["method"]["steps"] = 2
            if name == "seed":
                body["seed"] += 1
            if name == "code":
                body["code"].pop("V3/reentry/predict.py")
            path.write_text(json.dumps(body))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "mixed prediction"):
                score.scope(self.root, True, self.base)

    def test_full_schedule_and_small_turn_pixels(self):
        for key in set(self.base["keys"]) - set(self.base["active"]):
            self.fixture(key)
        manifest = dict(self.base["inference"], code=self.code, arm=self.root.name)
        path = score.RUN / "candidate-complete.json"
        path.write_text(json.dumps(manifest))
        files, _ = score.scope(self.root, False, self.base)
        self.assertEqual(len(files), 47)
        path.write_text(json.dumps(dict(manifest, steps=dict(manifest["steps"], tr2=4))))
        with self.assertRaisesRegex(ValueError, "changed steps"):
            score.scope(self.root, False, self.base)
        path.write_text(json.dumps(manifest))
        case = self.root / "tr2/result.json"
        case.write_text(json.dumps(dict(score.read(case), rgb_sha256="changed")))
        with self.assertRaisesRegex(ValueError, "small-turn"):
            score.scope(self.root, False, self.base)

    def test_control_changes_and_duplicate_ids_rejected(self):
        path = self.root / "curve-01/result.json"
        original = score.read(path)
        row = deepcopy(next(w for w in self.base["windows"] if w["key"] == "curve-01"))
        for field in ("noise_sha256", "clip_sha256", "target_c2w_m"):
            body = deepcopy(original)
            body["trace"][field] = None
            path.write_text(json.dumps(body))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed " + field):
                score.c.check_case(path.parent, row, self.base["protocol"]["K"])
        verify.continuity.check_identity(row)
        proposals = row["tracking_input"]["proposals"]
        proposals.append(proposals[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify.continuity.check_identity(row)


class AssociationContract(unittest.TestCase):
    def test_old_and_new_counts_under_the_same_protocol(self):
        for partial in (True, False):
            with self.subTest(partial=partial):
                stable, _ = identity.audit("stable", partial)
                with patch.object(identity, "RUN", score.prior.RUN):
                    smooth, _ = identity.audit("smooth", partial)
                with patch.object(identity,"RUN",score.RUN.parent/"v3-occlusion-20261214"):
                    daylight, _ = identity.audit("daylight", partial)
                for report, end, late, pairs in ((stable, 1, 11, 4), (smooth, 5, 20, 10),(daylight, 6, 26, 16)):
                    g = report["groups"]["large_right"]
                    self.assertEqual((g["end"]["matched"], g["end"]["real"]), (end, 14))
                    self.assertEqual(g["late"]["detection"]["matched"], late)
                    self.assertEqual(g["late"]["detection"]["real"], 60)
                    self.assertEqual(g["late"]["pooled"]["continuous_pairs"], pairs)
                    self.assertEqual(g["late"]["pooled"]["real_pairs"], 37)


if __name__ == "__main__":
    unittest.main()
