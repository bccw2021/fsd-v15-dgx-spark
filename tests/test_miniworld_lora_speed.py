"""CPU controls for the fixed new-development speed/quality evaluation matrix."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np

from evaluate_miniworld_lora_speed import (
    ARMS, METRICS, TIMINGS, EVAL_SOURCES, parser, run_matrix, read_reference,
    load_reference_arrays, numerical_comparison, stream_timing, summarize,
)
from miniworld_runtime import sha256


def samples():
    return [{"sample_id": f"sample-{i:02}", "route": f"route-{i // 8}",
        "recording_day": f"day-{i // 8}", "partition": "dev", "split": "val"}
        for i in range(32)]


def rows():
    result = []
    for sample in samples():
        for arm in ARMS:
            result.append({**sample, "mode": arm["mode"], "sampling_steps": arm["steps"],
                "vae_dtype": arm["vae_dtype"], **{key: .1 for key in METRICS},
                **{key: .5 for key in TIMINGS}, "evaluated_frame_indices": list(range(1, 9)),
                "noise_sha256": sample["sample_id"] + "-noise", "condition_sha256": "condition",
                "observed_seed_sha256": "seed", "quality_delta_vs_main_candidate": {key: 0. for key in METRICS},
                "vs_main_raw": {"rgb_exact": True, "latent_exact": True,
                    "rgb_max_abs_0_255": 0, "latent_max_abs": 0.}})
    return result


class ReferenceFixture:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.ids = ["one", "two"]
        self.candidate = {"step": 1000, "sha256": "checkpoint"}
        self.inv = {"manifest_sha256": "manifest", "cache_index_sha256": "cache",
            "data_rows": {sid: {"route": sid + "-route", "recording_day": sid + "-day"}
                          for sid in self.ids}}
        self.plan = {"manifest_sha256": "manifest", "cache_index_sha256": "cache",
            "sampling_steps": 8, "cfg": 1., "seed": 17, "metric_frames": list(range(1, 9)),
            "scales": [.01, 0.], "checkpoints": [self.candidate],
            "samples": [{"sample_id": sid, "partition": "dev"} for sid in self.ids],
            "code_sha256": {name: sha256(ROOT / name) for name in EVAL_SOURCES}}
        self.rows = []
        for sid in self.ids:
            path = self.folder / f"{sid}.npz"
            np.savez_compressed(path, prediction=np.zeros((9, 256, 448, 3), dtype=np.uint8),
                latents=np.zeros((1, 48, 3, 16, 28), dtype=np.float32))
            self.rows.append({"sample_id": sid, "mode": "lora1000_scale0.01", "partition": "dev",
                **self.inv["data_rows"][sid], "raw_file": path.name, "raw_sha256": sha256(path),
                "noise_sha256": sid + "-noise", "evaluated_frame_indices": list(range(1, 9))})
        self.write()

    def write(self):
        (self.folder / "plan.json").write_text(json.dumps(self.plan))
        (self.folder / "results.json").write_text(json.dumps({"plan": self.plan, "rows": self.rows,
            "summary": {"lora1000_scale0.01": {key: .1 for key in METRICS}}}))

    def read(self):
        return read_reference(self.folder, self.inv, self.candidate, .01, self.ids)


class SpeedTests(unittest.TestCase):
    def test_fixed_matrix_and_cli_reject_test_or_precision_selection(self):
        self.assertEqual([(arm["steps"], arm["vae_dtype"]) for arm in ARMS],
            [(s, d) for s in (8, 4, 2) for d in ("float32", "bfloat16")])
        base = ["--run", "run", "--data-run", "data", "--step", "1000", "--scale", ".01", "--out", "out"]
        args = parser().parse_args(base + ["--cudnn-benchmark", "--channels-last-3d-weights"])
        self.assertTrue(args.cudnn_benchmark); self.assertTrue(args.channels_last_3d_weights)
        self.assertIsNone(args.reference)
        for extra in (["--partition", "test"], ["--test"], ["--steps", "1"],
                      ["--vae-dtype", "float16"], ["--scale", "1"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit): parser().parse_args(base + extra)

    def test_each_arm_warms_twice_before_exactly_32_measured_predictions(self):
        events, records = [], []
        def warmup(sample, arm, phase):
            events.append((arm["mode"], phase)); return {"phase": phase}
        def predict(sample, arm):
            events.append((arm["mode"], "measured")); return sample["sample_id"], arm["steps"], {}
        warmups = run_matrix(samples(), warmup=warmup, predict=predict,
            record=lambda sample, arm, *value: records.append((sample["sample_id"], arm["mode"], value)))
        self.assertEqual(len(records), 192); self.assertEqual(len(warmups), 6)
        self.assertEqual(len(set((sid, mode) for sid, mode, _ in records)), 192)
        for i, arm in enumerate(ARMS):
            portion = events[i * 34:(i + 1) * 34]
            self.assertEqual(portion[:2], [(arm["mode"], "first_pass_after_configuration"),
                                          (arm["mode"], "second_warmup_pass")])
            self.assertEqual(portion[2:], [(arm["mode"], "measured")] * 32)

    def test_controller_rejects_test_and_mixed_split_before_callbacks(self):
        for field, value in (("partition", "test"), ("split", "train"), ("eval_partition", "test")):
            cohort = samples(); cohort[5][field] = value
            calls = []
            with self.subTest(field=field), self.assertRaises(ValueError):
                run_matrix(cohort, warmup=lambda *x: calls.append(x), predict=lambda *x: calls.append(x), record=lambda *x: calls.append(x))
            self.assertEqual(calls, [])

    def test_phase_timings_use_ready_deadlines_not_dividing_total_by_two(self):
        timing = stream_timing(2.0, [.4, .3], [1.3, 1.99], [.89, .38])
        self.assertEqual(timing["first_four_future_ready_seconds"], 1.3)
        self.assertAlmostEqual(timing["second_four_future_interval_seconds"], .69)
        self.assertAlmostEqual(timing["decode_seconds"], .7)
        self.assertAlmostEqual(timing["sampler_and_overhead_seconds"], 1.3)
        for args in ((1., [.5], [.7], [.2]), (1., [.1, .2], [.8, .7], [.3, .3]),
                     (1., [.1, .2], [.8, 1.01], [.3, .3]),
                     (1., [.6, .6], [.8, .9], [.3, .3]),
                     (float("nan"), [.1, .2], [.5, .9], [.3, .3])):
            with self.subTest(args=args), self.assertRaises(ValueError): stream_timing(*args)

    def test_pixel_comparison_handles_uint8_subtraction_and_float_differences(self):
        ref = np.zeros((2, 2, 2, 3), dtype=np.uint8)
        pred = ref.copy(); pred[1, 0, 0, 0] = 255
        latent = np.zeros((1, 2, 3, 2, 2), dtype=np.float32)
        changed = latent.copy(); changed[0, 0, 2, 0, 0] = .125
        result = numerical_comparison(pred, changed, ref, latent)
        self.assertEqual(result["rgb_max_abs_0_255"], 255)
        self.assertEqual(result["latent_max_abs"], .125)
        self.assertEqual(result["rgb_max_abs_per_frame"], [0, 255])
        self.assertFalse(result["rgb_exact"]); self.assertFalse(result["latent_exact"])
        same = numerical_comparison(ref, latent, ref, latent)
        self.assertTrue(same["rgb_exact"]); self.assertTrue(same["latent_exact"])

    def test_summary_has_p50_p95_max_and_equal_route_quality(self):
        data = rows()
        for i, row in enumerate(data): row["generation_seconds"] = float(i // 6 + 1)
        result = summarize(data, [s["sample_id"] for s in samples()])
        self.assertEqual(set(result), {a["mode"] for a in ARMS})
        for summary in result.values():
            self.assertEqual(summary["windows"], 32); self.assertEqual(summary["routes"], 4)
            stats = summary["timing_seconds"]["generation_seconds"]
            self.assertEqual(stats["p50"], 16.5); self.assertEqual(stats["max"], 32)
            self.assertAlmostEqual(stats["p95"], float(np.percentile(np.arange(1, 33), 95)))
            self.assertTrue(summary["reference_comparison"]["all_rgb_exact"])

    def test_summary_rejects_coverage_noise_condition_or_reported_arm_changes(self):
        ids = [sample["sample_id"] for sample in samples()]
        for mutate in (lambda d: d.pop(), lambda d: d.append(copy.deepcopy(d[0])),
            lambda d: d[0].update(noise_sha256="other"), lambda d: d[0].update(condition_sha256="other"),
            lambda d: d[0].update(sampling_steps=1), lambda d: d[0].update(vae_dtype="float16"),
            lambda d: d[0].update(partition="test"), lambda d: d[0].update(generation_seconds=float("nan")),
            lambda d: d[0].update(evaluated_frame_indices=list(range(9)))):
            data = rows(); mutate(data)
            with self.assertRaises(ValueError): summarize(data, ids)

    def test_reference_hash_identity_and_array_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = ReferenceFixture(folder); reference = fixture.read()
            rgb, latent = load_reference_arrays(reference, "one")
            self.assertEqual(rgb.shape, (9, 256, 448, 3)); self.assertEqual(latent.shape, (1, 48, 3, 16, 28))
            with (Path(folder) / "one.npz").open("ab") as handle: handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"): load_reference_arrays(reference, "one")
            with self.assertRaises(ValueError): fixture.read()

    def test_reference_rejects_other_checkpoint_source_cohort_precision_and_test(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = ReferenceFixture(folder)
            original_plan, original_rows = copy.deepcopy(fixture.plan), copy.deepcopy(fixture.rows)
            for mutate in (lambda f: f.plan.update(manifest_sha256="other"),
                lambda f: f.plan.update(sampling_steps=4), lambda f: f.plan.update(seed=18),
                lambda f: f.plan.update(checkpoints=[{"step": 1000, "sha256": "wrong"}]),
                lambda f: f.plan.update(code_sha256={}), lambda f: f.plan["samples"].pop(),
                lambda f: f.rows[0].update(partition="test"), lambda f: f.rows[0].update(noise_sha256=None),
                lambda f: f.rows.append(copy.deepcopy(f.rows[0]))):
                fixture.plan, fixture.rows = copy.deepcopy(original_plan), copy.deepcopy(original_rows)
                mutate(fixture); fixture.write()
                with self.assertRaises(ValueError): fixture.read()


if __name__ == "__main__":
    unittest.main(verbosity=2)
