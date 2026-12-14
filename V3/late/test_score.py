"""CPU regression checks on archived stable outputs. All modified copies stay in /tmp."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import score as s, verify


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = s.stable()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        run = Path(tmp.name)
        override = patch.object(s, "RUN", run)
        override.start()
        self.addCleanup(override.stop)
        self.root = run / "paired"
        self.root.mkdir()
        self.code = dict(self.ref["inference"]["code"])
        self.code["V3/late/predict.py"] = s.sha(s.e.ROOT / "V3/late/predict.py")
        for key in self.ref["active"]:
            self.copy_case(key)

    def copy_case(self, key):
        dest = self.root / key
        dest.mkdir()
        for p in (s.STABLE / key).iterdir():
            if p.name == "result.json":
                data = s.read(p)
                data["trace"]["variant"] = self.root.name
                data["code"] = self.code
                (dest / p.name).write_text(json.dumps(data))
            else:
                (dest / p.name).symlink_to(p)

    def test_preview_stays_fixed(self):
        before = s.scope(self.root, True, self.ref)
        self.copy_case("tr2")
        after = s.scope(self.root, True, self.ref)
        self.assertEqual(before, after)
        self.assertEqual(set(before[0]), set(self.ref["active"]))
        self.assertEqual(set(before[1]["steps"].values()), {4})
        with self.assertRaisesRegex(ValueError, "47 fixed"):
            s.scope(self.root, False, self.ref)
        (self.root / "curve-01").rename(self.root / ".pending-01")
        with self.assertRaisesRegex(ValueError, "7 fixed"):
            s.scope(self.root, True, self.ref)

    def test_full_schedule_and_unchanged_small_turns(self):
        for key in self.ref["keys"]:
            if key not in self.ref["active"]:
                self.copy_case(key)
        manifest = dict(self.ref["inference"], code=self.code, arm=self.root.name)
        path = s.RUN / "paired-complete.json"
        path.write_text(json.dumps(manifest))
        files, _ = s.scope(self.root, False, self.ref)
        self.assertEqual(len(files), 47)
        manifest["steps"] = dict(manifest["steps"], tr2=4)
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "changed steps"):
            s.scope(self.root, False, self.ref)
        manifest["steps"]["tr2"] = 2
        path.write_text(json.dumps(manifest))
        case = self.root / "tr2/result.json"
        case.write_text(json.dumps(dict(s.read(case), rgb_sha256="different")))
        with self.assertRaisesRegex(ValueError, "small-turn"):
            s.scope(self.root, False, self.ref)

    def test_reject_mixed_method_weights_and_code(self):
        case = self.root / "curve-03/result.json"
        original = s.read(case)
        for field in ("steps", "tuning", "code"):
            data = deepcopy(original)
            if field == "steps":
                data["trace"]["method"]["steps"] = 2
            elif field == "tuning":
                data["tuning"]["gate_sha"] = "wrong"
            else:
                data["code"]["V3/late/predict.py"] = "wrong"
            case.write_text(json.dumps(data))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "mixed prediction"):
                s.scope(self.root, True, self.ref)

    def test_source_camera_and_noise_must_match(self):
        case = self.root / "curve-01/result.json"
        original = s.read(case)
        row = dict(key="curve-01")
        for field in ("noise_sha256", "clip_sha256", "target_c2w_m"):
            data = deepcopy(original)
            data["trace"][field] = None
            case.write_text(json.dumps(data))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed " + field):
                s.c.check_case(case.parent, row, self.ref["protocol"]["K"])

    def test_pairing_does_not_accept_duplicate_identity(self):
        row = deepcopy(next(w for w in self.ref["windows"] if w["key"] == "curve-01"))
        verify.continuity.check_identity(row)
        proposals = row["tracking_input"]["proposals"]
        proposals.append(proposals[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify.continuity.check_identity(row)

    def test_separate_output_paths(self):
        preview = s.paths("paired", True)
        full = s.paths("paired", False)
        self.assertTrue(set(preview).isdisjoint(full))
        for arm in ("stable", "../stable", "object", "vehicles", "sensor"):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                s.paths(arm, False)


if __name__ == "__main__":
    unittest.main()
