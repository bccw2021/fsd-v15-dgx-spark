"""CPU checks for old-development ancestry and audited baseline reuse."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]

import numpy as np
import torch
import evaluate_miniworld_lora_olddev as old


def sample(sid="a", day=1, speed=0.):
    date = f"2018-01-{day:02d}"
    return {"sample_id": sid, "route": f"car|{date}--10-00-00", "recording_day": date,
        "partition": "dev", "eval_partition": "dev", "split": "val", "source_sha256": "source",
        "rgb": torch.zeros(9, 256, 448, 3, dtype=torch.uint8),
        "history_timestamp_s": torch.tensor([1., 1.1, 1.2, 1.3], dtype=torch.float64),
        "history_speed_timestamp_s": torch.tensor([.98, 1.08, 1.18, 1.28], dtype=torch.float64),
        "history_speed_mps": torch.full((4,), speed), "cutoff_timestamp_s": 1.3}


def inventory_fixture():
    rows = {}
    for day in range(1, 5):
        for index in range(4):
            sid = f"d{day}-{index}"
            rows[sid] = {"sample_id": sid, "route": f"route{day}", "recording_day": f"2018-01-{day:02d}", "split": "val", "eval_partition": "dev"}
    rows["sealed"] = {"sample_id": "sealed", "route": "sealed", "recording_day": "2018-02-01", "split": "val", "eval_partition": "test"}
    return {"data_rows": rows}


def baseline_row(s, mode):
    row = {**{k: s[k] for k in ("sample_id", "route", "recording_day", "partition")}, "mode": mode,
        "evaluated_frame_indices": list(range(1, 9)), "lpips": .1, "ssim": .9, "psnr_db": 30.}
    if mode == "repeat_current":
        return row
    row.update(noise_sha256="a" * 64, condition_metadata={"cutoff_timestamp_s": s["cutoff_timestamp_s"],
        "speed_mps": float(s["history_speed_mps"][-1]), "feature_mode": "correct" if mode == "incumbent" else "none",
        "units_per_meter": .01 if mode == "incumbent" else 0.})
    if mode == "incumbent":
        row.update(steps=8, cfg=1.)
    else:
        row.update(noise_seed=old.sample_seed(s["sample_id"], 17), sampler={"steps_per_chunk": 8, "cfg_scale": 1.})
    return row


def write_baseline_fixture(directory, s):
    directory = Path(directory)
    plan = {"samples": [{k: s[k] for k in ("sample_id", "route", "recording_day", "partition")}],
        "manifest_sha256": "manifest", "cache_index_sha256": "cache", "sampling_steps": 8,
        "cfg": 1., "seed": 17, "metric_frames": list(range(1, 9)), "code_sha256": {}}
    rows = [baseline_row(s, mode) for mode in old.BASELINES]
    for name, value in (("plan.json", plan), ("results.json", {"plan": plan, "rows": rows, "metric": {"test": "fixture"}})):
        (directory / name).write_text(json.dumps(value))
    (directory / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    path = directory / f"{s['sample_id']}-frames.npz"
    rgb = s["rgb"].numpy()
    np.savez_compressed(path, truth=rgb, **{mode: rgb for mode in old.BASELINES})
    audit = {"status": "passed", "windows": 16, "paired_noise_all_windows": True,
        "source_sha256": {key: old.sha256(directory / filename) for key, filename in (("results", "results.json"), ("plan", "plan.json"), ("rows", "rows.jsonl"))},
        "frame_artifact_sha256": {path.name: old.sha256(path)}}
    (directory / "audit.json").write_text(json.dumps(audit))
    return {"manifest_sha256": "manifest", "cache_index_sha256": "cache", "data_rows": {s["sample_id"]: {"sha256": "source"}}}


def comparison_rows(samples):
    rows = []
    for s in samples:
        for mode in old.MODES:
            value = (.05 if s["recording_day"] == "2018-01-01" else .35) if mode == "candidate" else .2
            rows.append({**{k: s[k] for k in ("sample_id", "route", "recording_day", "partition")},
                "cohort": "olddev16", "mode": mode, "lpips": value, "ssim": 1 - value, "psnr_db": 30 - 10 * value,
                "noise_sha256": None if mode == "repeat_current" else "a" * 64,
                "evaluated_frame_indices": list(range(1, 9))})
    return rows


class OldDevTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_complete_olddev_only_selection(self):
        inv = inventory_fixture()
        rows = old.olddev_rows(inv)
        self.assertEqual(len(rows), 16)
        self.assertNotIn("sealed", rows)
        for mode in ("missing", "source_split", "dates"):
            altered = copy.deepcopy(inv)
            if mode == "missing":
                del altered["data_rows"]["d1-0"]
            elif mode == "source_split":
                altered["data_rows"]["d1-0"]["split"] = "train"
            else:
                for row in altered["data_rows"].values():
                    row["recording_day"] = "same"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                old.olddev_rows(altered)

    def test_union_of_all_ancestor_training_dates_must_be_disjoint(self):
        rows = old.olddev_rows(inventory_fixture())
        candidate = {"training_provenance": {"training_recording_days": ["2017-01-01"]}}
        self.assertEqual(old.assert_olddev_disjoint(candidate, rows)["intersection"], [])
        candidate["training_provenance"]["training_recording_days"].append("2018-01-03")
        with self.assertRaisesRegex(ValueError, "overlap"):
            old.assert_olddev_disjoint(candidate, rows)
        with self.assertRaises(ValueError):
            old.assert_olddev_disjoint({"training_provenance": {"training_recording_days": []}}, rows)

    def test_overlap_blocks_before_old_pixels_and_gpu_are_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "manifest.json"; p.write_text("{}")
            new_inv = {"manifest_path": str(p), "data_rows": {"new": {"recording_day": "2018-03-01"}}}
            candidate = {"training_provenance": {"training_recording_days": ["2018-01-03"]}}
            argv = ["olddev", "--run", "unused", "--data-run", "unused", "--step", "1000", "--scale", ".01", "--out", str(Path(directory) / "output")]
            with patch.object(sys, "argv", argv), patch.object(old, "setup"), patch.object(old, "sha256", return_value="hash"), patch.object(old, "new_inventory", return_value=new_inv), patch.object(old, "newdev_ids", return_value=["new"]), patch.object(old, "validate_candidate", return_value=candidate), patch.object(old, "old_inventory", return_value=inventory_fixture()), patch.object(old, "old_load_samples") as load, patch.object(old, "MotionEngine") as engine:
                with self.assertRaisesRegex(ValueError, "overlap"):
                    old.main()
                load.assert_not_called()
                engine.assert_not_called()

    def test_audited_baseline_pixels_and_source_identity_can_be_reused(self):
        s = sample()
        with tempfile.TemporaryDirectory() as directory:
            inv = write_baseline_fixture(directory, s)
            arrays, rows, provenance = old.load_baselines(directory, inv, [s])
            self.assertEqual(set(arrays["a"]), set(old.BASELINES))
            self.assertEqual(len(rows), 3)
            self.assertFalse(provenance["historical_timings_are_contemporaneous"])
            old.check_noise("a" * 64, rows, "a")
            with self.assertRaisesRegex(ValueError, "noise"):
                old.check_noise("b" * 64, rows, "a")
            changed = dict(s, source_sha256="different")
            with self.assertRaisesRegex(ValueError, "source NPZ"):
                old.load_baselines(directory, inv, [changed])
            changed = dict(s, rgb=s["rgb"].clone()); changed["rgb"][0, 0, 0, 0] = 1
            with self.assertRaisesRegex(ValueError, "target RGB"):
                old.load_baselines(directory, inv, [changed])

    def test_modified_baseline_artifacts_and_reports_are_rejected(self):
        s = sample()
        for filename in ("a-frames.npz", "results.json", "rows.jsonl"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                inv = write_baseline_fixture(directory, s)
                path = Path(directory) / filename
                with path.open("ab") as handle:
                    handle.write(b" ")
                with self.assertRaisesRegex(ValueError, "changed"):
                    old.load_baselines(directory, inv, [s])

    def test_baseline_sampler_seed_pose_and_future_frame_scope_are_fixed(self):
        s = sample()
        for mutation in ("seed", "steps", "pose", "speed", "frames", "identity"):
            row = baseline_row(s, "frozen_base")
            if mutation == "seed":
                row["noise_seed"] += 1
            elif mutation == "steps":
                row["sampler"]["steps_per_chunk"] = 4
            elif mutation == "pose":
                row["condition_metadata"]["units_per_meter"] = .01
            elif mutation == "speed":
                row["condition_metadata"]["speed_mps"] = 99.
            elif mutation == "frames":
                row["evaluated_frame_indices"] = list(range(9))
            else:
                row["sample_id"] = "different"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                old.baseline_row_contract(row, s, "frozen_base")

    def test_summary_has_equal_route_paired_ci_and_separate_speed_groups(self):
        samples = [sample("a", speed=0.), sample("b", 2, speed=2.), sample("c", 2, speed=10.)]
        result = old.summarize(comparison_rows(samples), samples)
        self.assertAlmostEqual(result["summary"]["candidate"]["lpips"], .2)
        paired = result["paired_differences"]["candidate_minus_incumbent"]["lpips"]
        self.assertAlmostEqual(paired["route_equal_mean"], 0.)
        self.assertEqual(paired["bootstrap_replicates"], 10000)
        self.assertEqual(paired["bootstrap_seed"], 17)
        self.assertEqual(len(result["observed_speed_groups"]), 3)
        self.assertFalse(result["overall_passed"])
        self.assertFalse(result["test_evaluated"])
        for speed, expected in ((.1, "stopped_le_0.1mps"), (5., "low_speed_0.1_to_5mps"), (5.1, "moving_gt_5mps")):
            self.assertEqual(old.speed_group(speed), expected)

    def test_summary_rejects_missing_noise_or_cross_cohort_pairing(self):
        samples = [sample("a"), sample("b", 2)]
        original = comparison_rows(samples)
        for mutation in ("missing", "noise", "no_noise", "newdev", "test", "frame_zero"):
            rows = copy.deepcopy(original)
            if mutation == "missing":
                rows.pop()
            elif mutation == "noise":
                rows[-1]["noise_sha256"] = "different"
            elif mutation == "no_noise":
                for row in rows:
                    row["noise_sha256"] = None
            elif mutation == "newdev":
                rows[-1]["cohort"] = "newdev32"
            elif mutation == "test":
                rows[-1]["partition"] = "test"
            else:
                rows[-1]["evaluated_frame_indices"] = list(range(9))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                old.summarize(rows, samples)


if __name__ == "__main__":
    unittest.main(verbosity=2)
