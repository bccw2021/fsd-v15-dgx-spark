"""Shape/identity tests. No fixture is saved under runs."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import score as s


class Masks(unittest.TestCase):
    def test_regions_skip_missing_and_keep_last_pixel(self):
        # Distinct RGB errors on the last row/column. The reconstruction at t=0 is ignored.
        truth = np.zeros((9, 3, 5, 3), np.uint8)
        candidate = truth.copy()
        candidate[0] = 250
        candidate[1, -1, -1] = 255
        candidate[-1] = 20
        missing = np.zeros((8, 3, 5), bool)
        missing[0, -1, -1] = True
        missing[-1] = True
        retrieved = np.zeros_like(missing)
        retrieved[0] = missing[0]
        result = s.regions({"case": candidate, "same": truth}, truth, missing, retrieved, missing & False, missing & ~retrieved)
        self.assertEqual((result["valid_frames"], result["pixels"], result["retrieved_pixels"]), (2, 16, 1))
        self.assertIsNone(result["frames"][1]["metrics"])
        self.assertEqual(result["mean"]["case"], {"mae": 137.5, "grad_mae": 127.5})
        self.assertEqual(result["mean"]["same"], {"mae": 0, "grad_mae": 0})
        self.assertEqual(result["retrieved_mean"]["case"]["grad_mae"], 255)
        self.assertEqual(result["void_mean"]["case"]["grad_mae"], 0)
        empty = s.regions({"case": candidate}, truth, *([retrieved & False]*4))
        self.assertIsNone(empty["mean"])
        values = [dict(key="s", route="x", outside=result), dict(key="t", route="x", outside=empty)]
        combined = s.regional_summary(values)
        self.assertEqual(combined["valid_windows"], 1)
        self.assertEqual(combined["valid_routes"], 1)
        self.assertEqual(combined["route_mean"], result["mean"])
        self.assertEqual(combined["by_time"][-1]["route_mean"]["case"]["mae"], 20)

    def test_mask_contract(self):
        missing = np.zeros(s.MASK_SHAPE, bool)
        retrieved = missing.copy()
        retrieved[0, 1, 2] = True
        with TemporaryDirectory() as folder:
            p = Path(folder)
            np.savez_compressed(p / "masks.npz", outside=missing, retrieved=retrieved, current=missing, void=missing)
            with self.assertRaisesRegex(ValueError, "outside"):
                s.masks(p, "search")
            np.savez_compressed(p / "masks.npz", outside=retrieved, retrieved=retrieved, current=missing, void=missing)
            with self.assertRaisesRegex(ValueError, "mask-only"):
                s.masks(p, "mask")
            s.masks(p, "search")
            np.savez_compressed(p / "masks.npz", outside=retrieved, retrieved=retrieved, current=retrieved, void=missing)
            with self.assertRaisesRegex(ValueError, "partitioned"):
                s.masks(p, "search")
            np.savez_compressed(p / "masks.npz", outside=retrieved.astype(float), retrieved=retrieved, current=missing, void=missing)
            with self.assertRaisesRegex(ValueError, "mask dtype"):
                s.masks(p, "tuned")


@unittest.skipUnless((s.old.RUN / "aligned/metrics.json").exists(), "Requires V3 archives")
class Archived(unittest.TestCase):
    def test_paired_archive(self):
        prev = s.read(s.old.PRIOR / "scores.json")
        jobs = {j["key"]: j for j in s.read(s.e.I / "gpu.json")}
        names = ("curve-01", "curve-04")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            controls, _ = s.read_controls(root, "mask", prev, set(prev["keys"]))
            rows = []
            for w in prev["windows"]:
                key = w["key"]
                if key not in names:
                    continue
                source, dest = s.old.RUN / "aligned" / key, root/key
                dest.mkdir()
                for field in ("input.npy", "rgb.npy", "K.npy", "driver.json"):
                    shutil.copyfile(source/field, dest/field)
                # A temporary replay of archived output tests scoring consistency only.
                meta = s.read(source/"result.json")
                meta["trace"]["variant"] = "mask"
                (dest/"result.json").write_text(json.dumps(meta))
                with np.load(s.old.RUN/"padding"/key/"footprint.npz") as archive:
                    missing = archive["border"]
                np.savez_compressed(dest/"masks.npz", outside=missing, retrieved=missing & False,
                                    current=missing & False, void=missing)
                shutil.copyfile(source/"rgb.npy", dest/"draft.npy")
                meta.update(masks_sha256=s.sha(dest/"masks.npz"), draft_sha256=meta["rgb_sha256"], lookup_s=0)
                meta["trace"]["shared"]["mask_counts"] = {k: m.sum((1,2)).tolist()
                    for k,m in s.masks(dest,"mask").items()}
                (dest/"result.json").write_text(json.dumps(meta))
                row = s.old.window(dest, "mask", w, prev["protocol"]["K"], jobs[key])
                rows.append(s.extend_window(root, "mask", row, controls))
            out = s.summarize(rows, "mask", controls)
            json.dumps(out, allow_nan=False)
            self.assertEqual(out["outside"]["route_mean"]["mask"], out["outside"]["route_mean"]["aligned"])
            self.assertEqual(out["route_mean"]["images"]["mask"], out["route_mean"]["images"]["aligned"])
            self.assertIsNone(out["comparisons"]["aligned"]["checks"]["passed"])
            self.assertFalse(out["comparisons"]["aligned"]["checks"]["outside"])
            self.assertTrue(out["comparisons"]["aligned"]["checks"]["coverage"])
            self.assertEqual(out["comparisons"]["aligned"]["valid_windows"], 2)
            self.assertEqual(out["comparisons"]["V3"]["valid_windows"], 1)
            changed = deepcopy(rows)
            changed[0]["stats"]["mask"] = None
            reduced = s.summarize(changed, "mask", controls)
            self.assertEqual(reduced["comparisons"]["aligned"]["lost_keys"], [changed[0]["key"]])
            self.assertFalse(reduced["comparisons"]["aligned"]["checks"]["coverage"])
            self.assertEqual(out["outside"], reduced["outside"])
            self.assertEqual(out["route_mean"], reduced["route_mean"])


if __name__ == "__main__":
    unittest.main()
