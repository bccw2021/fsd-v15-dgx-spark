"""CPU audit-binding and baseline-copy controls for later-checkpoint evaluation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_miniworld_lora_extension import (
    AUDIT_SOURCES, BASELINES, EVAL_SOURCES, validate_request, validate_reference,
    copy_verified, reused_rows, candidate_schedule, safe_raw,
)
from miniworld_runtime import sha256


class Fixture:
    def __init__(self, directory):
        self.root = Path(directory); self.run = self.root / "run"; self.out = self.root / "reference"
        self.run.mkdir(); (self.out / "raw").mkdir(parents=True)
        self.data = self.root / "dataset"; (self.data / "data").mkdir(parents=True)
        (self.data / "cache").mkdir()
        for path in (self.run / "experiment-plan.json", self.data / "data/manifest.json",
                     self.data / "cache/index.json", self.data / "optimization-contract.json"):
            path.write_text("{}")
        (self.run / "training-audit-0-1000.json").write_text(json.dumps({"status": "passed"}))
        self.ids = ["one", "two"]
        self.inv = {"manifest_path": str(self.data / "data/manifest.json"),
            "manifest_sha256": sha256(self.data / "data/manifest.json"),
            "cache_index_sha256": sha256(self.data / "cache/index.json"),
            "data_rows": {sid: {"sample_id": sid, "route": sid + "-route", "recording_day": sid + "-day",
                               "eval_partition": "dev", "split": "val"} for sid in self.ids}}
        self.incumbent = {"checkpoint": {"sha256": "b" * 64}, "training_recording_days": ["train-day"]}
        self.plan = {"incumbent": self.incumbent, "sampling_steps": 8, "cfg": 1., "seed": 17,
            "metric_frames": list(range(1, 9)), "scales": [.01, 0.],
            "checkpoints": [{"step": 500}, {"step": 1000}],
            "samples": [{"sample_id": sid, "partition": "dev", "route": sid + "-route", "recording_day": sid + "-day"} for sid in self.ids],
            **{key: self.inv[key] for key in ("manifest_sha256", "cache_index_sha256")},
            "code_sha256": {name: sha256(ROOT / name) for name in EVAL_SOURCES}}
        modes = [*BASELINES, *[f"lora{step}_scale{scale}" for step in (500, 1000) for scale in (.01, 0.)]]
        self.rows, self.raw_files, self.hashes = [], [], {}
        for sid in self.ids:
            path = self.out / "raw" / f"{sid}__truth.npz"
            np.savez_compressed(path, truth=np.zeros((2, 2, 2, 3), dtype=np.uint8))
            self.hashes[str(path.relative_to(self.out))] = sha256(path)
            for mode in modes:
                path = self.out / "raw" / f"{sid}__{mode}.npz"
                np.savez_compressed(path, prediction=np.zeros((2, 2, 2, 3), dtype=np.uint8))
                relative = str(path.relative_to(self.out)); digest = sha256(path)
                row = {"sample_id": sid, "mode": mode, "partition": "dev", "route": sid + "-route",
                    "recording_day": sid + "-day", "raw_file": relative, "raw_sha256": digest,
                    "evaluated_frame_indices": list(range(1, 9)), "generation_seconds": 2.5,
                    "lpips": 0., "lpips_per_frame": [0.] * 8, "ssim": 1., "ssim_per_frame": [1.] * 8,
                    "psnr_db": 120., "psnr_db_per_frame": [120.] * 8}
                if mode != "repeat_current":
                    row["noise_sha256"] = "a" * 64
                    row["condition_metadata"] = {"units_per_meter": 0. if mode == "frozen_base" else .01,
                                                   "feature_mode": "none" if mode == "frozen_base" else "correct"}
                self.rows.append(row); self.hashes[relative] = digest
                self.raw_files.append({"sample_id": sid, "mode": mode, "file": relative, "sha256": digest})
        self.audit_overrides = {}
        self.write()

    def write(self):
        pp, rp, lp = (self.out / name for name in ("plan.json", "results.json", "rows.jsonl"))
        pp.write_text(json.dumps(self.plan))
        rp.write_text(json.dumps({"plan": self.plan, "rows": self.rows, "raw_files": self.raw_files,
            "metric": {"name": "test-fixture"}, "selection_is_final_test_authorization": False}))
        lp.write_text("\n".join(json.dumps(row) for row in self.rows) + "\n")
        audit = {"schema": "miniworld-lora-development-audit-v1", "status": "passed",
            "test_images_or_predictions_read": False, "baselines_completed_before_LoRA_installation_schedule": True,
            "rows": len(self.rows), "windows": len(self.ids), "incumbent_ancestry": self.incumbent,
            "raw_artifact_sha256": self.hashes,
            "source_sha256": {"plan": sha256(pp), "results": sha256(rp), "rows": sha256(lp),
                "training_plan": sha256(self.run / "experiment-plan.json"),
                "manifest": self.inv["manifest_sha256"], "cache_index": self.inv["cache_index_sha256"],
                "optimization_contract": sha256(self.data / "optimization-contract.json"),
                "training_audit": sha256(self.run / "training-audit-0-1000.json"),
                **{key: sha256(ROOT / path) for key, path in AUDIT_SOURCES.items()}}}
        audit.update(self.audit_overrides)
        (self.out / "audit.json").write_text(json.dumps(audit))

    def read(self):
        return validate_reference(self.out, self.run, self.inv, self.ids, self.incumbent)


class ExtensionTests(unittest.TestCase):
    def test_request_only_later_ordered_candidates_and_both_scales(self):
        for steps in ([2000], [4000], [2000, 4000]): validate_request(steps, [.01, 0.])
        for steps, scales in (([1000], [.01, 0.]), ([4000, 2000], [.01, 0.]),
            ([2000, 2000], [.01, 0.]), ([2000], [.01]), ([2000], [0., 0.])):
            with self.assertRaises(ValueError): validate_request(steps, scales)

    def test_reference_accepts_passed_bound_baselines_and_marks_historical_times(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = Fixture(folder); reference = fixture.read()
            self.assertEqual(len(reference["baseline_rows"]), 6)
            self.assertEqual(len(reference["raw_files"]), 8)
            copied = reused_rows(reference)
            for old, new in zip(reference["baseline_rows"], copied):
                self.assertTrue(all(new[key] == value for key, value in old.items()))
                self.assertFalse(new["generation_timing_is_current_run"])
                self.assertEqual(new["measurement_origin"], "copied_from_audited_reference")
                self.assertEqual(new["generation_seconds"], 2.5)
            self.assertNotIn("measurement_origin", reference["baseline_rows"][0])

    def test_reference_rejects_missing_failed_or_stale_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = Fixture(folder)
            (fixture.out / "audit.json").unlink()
            with self.assertRaisesRegex(ValueError, "audit.json"): fixture.read()
            for override in ({"status": "failed"}, {"test_images_or_predictions_read": True},
                {"baselines_completed_before_LoRA_installation_schedule": False}, {"windows": 999}):
                fixture.audit_overrides = override; fixture.write()
                with self.assertRaises(ValueError): fixture.read()
            fixture.audit_overrides = {}; fixture.write()
            with (fixture.out / "results.json").open("a") as file: file.write(" ")
            with self.assertRaisesRegex(ValueError, "binds"): fixture.read()

    def test_reference_rejects_changed_source_metric_frames_cohort_or_incumbent(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = Fixture(folder); original = copy.deepcopy(fixture.plan)
            for mutate in (lambda p: p.update(code_sha256={}), lambda p: p.update(sampling_steps=4),
                lambda p: p.update(metric_frames=list(range(9))), lambda p: p["samples"].pop(),
                lambda p: p["samples"][0].update(partition="test"),
                lambda p: p.update(incumbent={"checkpoint": {"sha256": "wrong"}, "training_recording_days": ["train-day"]})):
                fixture.plan = copy.deepcopy(original); mutate(fixture.plan); fixture.write()
                with self.assertRaises(ValueError): fixture.read()

    def test_reference_rejects_noise_metric_and_raw_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = Fixture(folder); original = copy.deepcopy(fixture.rows)
            for mutate in (lambda r: r[1].update(noise_sha256="c" * 64),
                lambda r: r[0].update(evaluated_frame_indices=list(range(9))),
                lambda r: r[0].update(lpips_per_frame=[float("nan")] * 8),
                lambda r: r[1]["condition_metadata"].update(units_per_meter=1.)):
                fixture.rows = copy.deepcopy(original); mutate(fixture.rows); fixture.write()
                with self.assertRaises(ValueError): fixture.read()
            fixture.rows = original; fixture.write()
            with (fixture.out / fixture.rows[0]["raw_file"]).open("ab") as file: file.write(b"changed")
            with self.assertRaisesRegex(ValueError, "bytes"): fixture.read()

    def test_copy_preserves_exact_bytes_and_rejects_overwrite_wrong_hash_or_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = Fixture(folder); reference = fixture.read()
            item = reference["raw_files"][0]
            source = safe_raw(fixture.out, item["file"]); target = Path(folder) / "copied" / source.name
            copy_verified(source, target, item["sha256"])
            self.assertEqual(source.read_bytes(), target.read_bytes())
            self.assertNotEqual(source.stat().st_ino, target.stat().st_ino)
            with self.assertRaises(FileExistsError): copy_verified(source, target, item["sha256"])
            with self.assertRaises(ValueError): copy_verified(source, target.with_name("other"), "bad")
            for path in ("../elsewhere.npz", "/tmp/example.npz", "results.json"):
                with self.assertRaises(ValueError): safe_raw(fixture.out, path)

    def test_schedule_generates_only_new_candidates_never_any_baseline(self):
        samples = [{"sample_id": str(i), "partition": "dev", "split": "val"} for i in range(32)]
        checkpoints = [{"step": 2000}, {"step": 4000}]
        loads, predictions, recorded = [], [], []
        def predict(sample, scale):
            predictions.append((sample["sample_id"], scale)); return None, None, {}
        candidate_schedule(samples, checkpoints, [.01, 0.], load_candidate=lambda c: loads.append(c["step"]),
            predict=predict, record=lambda sample, mode, *values: recorded.append((sample["sample_id"], mode)))
        self.assertEqual(loads, [2000, 4000]); self.assertEqual(len(predictions), 128)
        self.assertEqual(len(set(recorded)), 128)
        self.assertFalse(any(mode in BASELINES for _, mode in recorded))
        samples[0]["partition"] = "test"; loads.clear()
        with self.assertRaises(ValueError):
            candidate_schedule(samples, checkpoints, [.01, 0.], load_candidate=lambda c: loads.append(c),
                predict=predict, record=lambda *args: None)
        self.assertEqual(loads, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
