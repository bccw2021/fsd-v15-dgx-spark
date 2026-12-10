"""Synthetic CPU tests only. No project footage or GPU is used."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from V2.atlas_views.geometry import path
from V2.atlas_views.inputs import default_K
from .metrics import LOCKED, SCHEDULE
from .wide_eval import (H, W, REGIONS, X, Y, checked_source, compare, cv2,
                        digest, edges, main, reference)


class WideTest(unittest.TestCase):
    def setUp(self):
        self.K = default_K()
        y, x = np.indices((874, 1164))
        self.wide = np.stack((x % 197, y % 211, (x + y) % 239), axis=-1).astype("uint8")

    def test_analytic_rays_and_partition(self):
        for sign, motion in [(-1, "pan_left"), (1, "pan_right")]:
            for i in (0, 1, 24, 60):
                reference_rgb, masks = reference(self.wide, self.K, path(motion, 61)[i])
                a = np.deg2rad(sign * i / 2)
                f = self.K[0, 0]
                x = (X - 223.5) / f
                y = (Y - 127.5) / f
                z = np.cos(a) - x*np.sin(a)
                s, t = (np.sin(a) + np.cos(a)*x) / z, y / z
                u, v = 582 + 910*s, 437 + 910*t
                invalid = (u < 0) | (u > 1163) | (v < 0) | (v > 873)
                front = (np.abs(f*s) <= 224) & (np.abs(f*t) <= 128)
                np.testing.assert_array_equal(masks["unknown"], invalid)
                np.testing.assert_array_equal(masks["overlap"], ~invalid & front)
                np.testing.assert_array_equal(masks["new"], ~invalid & ~front)
                np.testing.assert_array_equal(sum(m.astype(int) for m in masks.values()), 1)
                if i:
                    # The unknown outer band grows into the middle on a long pan.
                    # Check the side of the whole newly requested region.
                    self.assertGreater(sign*(X[~masks["overlap"]].mean()-223.5), 0)
                if i == 60:
                    self.assertTrue(invalid.any())
                if i <= 24:
                    self.assertFalse(invalid.any())
                # Independent remap may differ at fixed-point rounding boundaries.
                alt = cv2.remap(self.wide, u.astype("f"), v.astype("f"), cv2.INTER_LINEAR)
                self.assertLess(np.abs(reference_rgb.astype(float)-alt).mean(), .01)
        with self.assertRaises(ValueError):
            reference(self.wide, self.K, path("orbit_left", 61)[1])

    def test_unknown_does_not_affect_edges(self):
        image, masks = reference(self.wide, self.K, path("pan_right", 61)[60])
        altered = image.copy()
        altered[masks["unknown"]] = 255
        record = compare(altered, image, edges(image), masks)
        for key in ("overlap", "new"):
            self.assertEqual(record[key]["mae"], 0.)
            self.assertEqual(record[key]["edge_mae"], 0.)
        self.assertIsNone(record["unknown"]["mae"])
        self.assertIsNone(record["unknown"]["edge_mae"])

    def test_cutoff_and_cli_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("wide", "inputs"):
                (root / name).mkdir()
            Image.fromarray(self.wide).save(root / "wide/mock.png")
            poses = path("pan_left", 61)
            cutoff, _ = reference(self.wide, self.K, poses[0])
            def save_input(im):
                np.savez(root / "inputs/mock.npz", rgb=im[None], K=self.K)
            save_input(255 - cutoff)
            with self.assertRaisesRegex(ValueError, "differs"):
                checked_source(root, "mock")
            save_input(cutoff)
            folder = root / "mock-pan_left/custom"
            folder.mkdir(parents=True)
            rgb = np.stack([reference(self.wide, self.K, p)[0] for p in poses])
            rgb[0] = 0
            rgb[1:9] = 0
            for name, arr in [("K", self.K), ("poses", poses), ("rgb", rgb)]:
                np.save(folder / name, arr)
            meta = {k: "fixed" for k in LOCKED}
            meta.update(trajectory="pan_left", pose_sha=digest(poses), input_sha=digest(cutoff[None]),
                        frames=61, fps=10, first_last_s=6, rgb_sha=digest(rgb), history=1,
                        trace=dict.fromkeys(SCHEDULE, 1))
            (folder / "result.json").write_text(json.dumps(meta))
            args = ["--root", tmp, "--cases", "mock-pan_left", "--arms", "custom"]
            main(args)
            main(args + ["--check"])
            rec = json.loads((root / "wide.json").read_text())["mock-pan_left"]["custom"]
            self.assertEqual(len(rec["rows"]), 60)
            self.assertEqual(rec["rows"][0]["frame"], 1)
            for k in ("new", "overlap"):
                self.assertGreater(rec["first8"][k]["mae"], 1.)
                self.assertEqual(rec["last8"][k]["mae"], 0)
                self.assertEqual(rec["last36"][k]["mae"], 0)
                self.assertEqual(rec["first24"][k]["valid_frames"], 24)
            self.assertEqual(rec["all"]["unknown"]["valid_frames"], 0)
            self.assertEqual(sum(rec["all"][k]["pixels"] for k in REGIONS), 60*W*H)
            with Image.open(root / rec["panel"]) as panel:
                np.testing.assert_array_equal(np.asarray(panel)[:, 2*W:], np.vstack((rgb[24], rgb[60])))


if __name__ == "__main__":
    unittest.main()
