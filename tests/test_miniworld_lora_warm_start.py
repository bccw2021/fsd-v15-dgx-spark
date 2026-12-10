"""CPU controls for dev-only prior starts, reference parity and cost accounting."""
from __future__ import annotations
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_miniworld_lora_warm_start import (START_TIMES, LOW_TIMES, PRIOR_MODE,
    BASELINES, METRICS, parser, read_reference, current_rgb, prior_contract,
    initialization_hashes, run_controls, require_exact_reference, summarize)
from miniworld_runtime import sha256
from evaluate_miniworld_expanded import tensor_digest
from test_miniworld_lora_extension import Fixture


def samples():
    return [{"sample_id": f"sid{i:02}", "route": f"route{i//8}", "recording_day": f"day{i//8}",
        "partition": "dev", "split": "val"} for i in range(32)]


def rows():
    values = []
    for sample in samples():
        for mode in (*BASELINES, "lora500_scale0.01", PRIOR_MODE, *(f"t0_{t0}" for t0 in LOW_TIMES)):
            row = {**sample, "mode": mode, **{metric: .1 for metric in METRICS},
                "evaluated_frame_indices": list(range(1, 9)), "noise_sha256": sample["sample_id"] + "noise",
                "condition_sha256": "condition", "prior_sha256": "prior", "observed_seed_sha256": "seed",
                "generation_seconds": 2., "prior_encode_seconds": .7, "condition_seconds": .1,
                "standalone_inference_seconds_including_prior_encode": 2.8, "prior_seed_max_abs_error": .01}
            if mode.startswith("t0_"):
                row.update(sampling_steps=8, cfg=1., vae_dtype="float32", start_noise_time=float(mode[3:]))
            values.append(row)
    return values


class WarmEvaluatorTests(unittest.TestCase):
    def test_fixed_cli_has_no_test_steps_t0_or_precision_override(self):
        self.assertEqual(START_TIMES, (.25, .5, .75, 1.))
        base = ["--run", "run", "--data-run", "data", "--step", "500", "--scale", ".01",
            "--reference", "reference", "--out", "out"]
        self.assertEqual(parser().parse_args(base).step, 500)
        for extra in (["--test"], ["--partition", "test"], ["--steps", "2"], ["--t0", ".1"],
                      ["--vae-dtype", "bfloat16"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser().parse_args(base + extra)

    def test_current_frame_interface_cannot_read_future_video(self):
        frame = torch.zeros((256, 448, 3), dtype=torch.uint8)
        accesses = []
        class OnlyCurrent:
            def __getitem__(self, index):
                accesses.append(index)
                if index != 0:
                    raise AssertionError("Future RGB accessed")
                return frame
        sample = {**samples()[0], "rgb": OnlyCurrent()}
        observed = current_rgb(sample)
        self.assertEqual(accesses, [0]); self.assertTrue(torch.equal(observed, frame))
        observed.fill_(3); self.assertEqual(int(frame.sum()), 0)
        for bad in (torch.zeros((9, 256, 448, 3), dtype=torch.uint8), frame.float()):
            with self.assertRaises(ValueError): current_rgb({**sample, "rgb": [bad]})

    def test_prior_seed_bound_is_independent_of_future_latents(self):
        prior = torch.zeros((1, 48, 3, 16, 28)); seed = torch.zeros((1, 48, 1, 16, 28))
        prior[:, :, 1:] = 30.
        result = prior_contract(prior, seed)
        self.assertEqual(result["prior_seed_max_abs_error"], 0.)
        prior[:, :, :1] = .019
        self.assertLess(prior_contract(prior, seed)["prior_seed_max_abs_error"], .02)
        for bad in (prior + .03, prior.to(torch.bfloat16), prior[:, :, :1], prior * float("nan")):
            with self.assertRaises(ValueError): prior_contract(bad, seed)
        self.assertEqual(int(seed.sum()), 0)

    def test_mixed_hashes_match_sampling_formula_and_seed_clamp(self):
        seed = torch.full((1, 2, 1, 2, 2), 7.)
        prior = torch.full((1, 2, 3, 2, 2), 2.)
        noise = torch.full_like(prior, -3.)
        for t0 in START_TIMES:
            result = initialization_hashes(seed, noise, prior if t0 < 1 else None, t0)
            mixed = (1 - t0) * prior + t0 * noise
            self.assertEqual(result["mixed_initialization_sha256_before_seed_clamp"], tensor_digest(mixed))
            mixed[:, :, :1] = seed
            self.assertEqual(result["mixed_initialization_sha256_after_seed_clamp"], tensor_digest(mixed))
        self.assertTrue(torch.all(prior == 2)); self.assertTrue(torch.all(noise == -3))
        for t0 in (0., 1.01, .2):
            with self.assertRaises(ValueError): initialization_hashes(seed, noise, prior, t0)
        with self.assertRaises(ValueError): initialization_hashes(seed, noise, None, .5)

    def test_parity_precedes_exactly_one_encode_one_decode_three_low_arms_per_window(self):
        events, records = [], []
        def verify(sample):
            events.append(("parity", sample["sample_id"])); return {"rgb_exact": True, "latent_exact": True}
        def encode(sample):
            events.append(("encode", sample["sample_id"])); return object(), {"encoded": sample["sample_id"]}
        def decode(sample, prior, metadata):
            events.append(("decode", sample["sample_id"])); return prior, None, metadata
        def low(sample, prior, metadata, t0):
            events.append((t0, sample["sample_id"])); return prior, None, metadata
        run_controls(samples(), verify_reference=verify, encode_prior=encode, decode_prior=decode,
            generate_low=low, record=lambda sample, mode, *result: records.append((sample["sample_id"], mode, result)))
        self.assertEqual(events[0], ("parity", "sid00")); self.assertEqual(len(events), 161)
        self.assertEqual(len(records), 128)
        for i, sample in enumerate(samples()):
            portion = events[1+i*5:1+(i+1)*5]
            self.assertEqual([e[0] for e in portion], ["encode", "decode", *LOW_TIMES])
            group = records[i*4:(i+1)*4]
            self.assertTrue(all(item[2][0] is group[0][2][0] for item in group))

    def test_failed_parity_or_nondev_rejects_before_prior_or_other_callbacks(self):
        for cohort in (samples(), [{**samples()[0], "partition": "test"}], [{**samples()[0], "split": "train"}]):
            calls = []
            with self.assertRaises(ValueError):
                run_controls(cohort, verify_reference=lambda sample: {"rgb_exact": False, "latent_exact": True},
                    encode_prior=lambda *x: calls.append(x), decode_prior=lambda *x: calls.append(x),
                    generate_low=lambda *x: calls.append(x), record=lambda *x: calls.append(x))
            self.assertEqual(calls, [])

    def test_bound_same_candidate_reference_and_raw_parity(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = Fixture(folder)
            fixture.plan["checkpoints"][0]["sha256"] = "candidate"
            fixture.write(); candidate = {"step": 500, "sha256": "candidate"}
            ref = read_reference(fixture.out, fixture.run, fixture.inv, fixture.ids, fixture.incumbent, candidate, .01)
            self.assertEqual(ref["candidate_mode"], "lora500_scale0.01")
            self.assertEqual(len(ref["raw_files"]), 10)
            for bad in ({"step": 500, "sha256": "wrong"}, {"step": 2000, "sha256": "candidate"}):
                with self.assertRaises(ValueError):
                    read_reference(fixture.out, fixture.run, fixture.inv, fixture.ids, fixture.incumbent, bad, .01)
            sid = fixture.ids[0]; row = ref["candidate_rows"][sid]
            rgb = np.zeros((2, 2, 2, 3), dtype=np.uint8)
            latents = np.zeros((1, 2, 3, 2, 2), dtype=np.float32)
            path = fixture.out / row["raw_file"]
            np.savez_compressed(path, prediction=rgb, latents=latents); row["raw_sha256"] = sha256(path)
            self.assertTrue(require_exact_reference(rgb, latents, ref, sid)["rgb_exact"])
            bad = rgb.copy(); bad[0, 0, 0, 0] = 1
            with self.assertRaisesRegex(ValueError, "parity failed"):
                require_exact_reference(bad, latents, ref, sid)
            row["raw_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "changed"):
                require_exact_reference(rgb, latents, ref, sid)

    def test_route_summary_is_paired_future_only_and_charges_encode_to_each_arm(self):
        values = rows(); result = summarize(values, samples(), "lora500_scale0.01")
        self.assertFalse(result["overall_passed"]); self.assertFalse(result["test_evaluated"])
        self.assertEqual(result["bootstrap_draws"], 10000)
        self.assertEqual(result["bootstrap_seed"], 17)
        self.assertEqual(len(result["per_route"]["t0_0.25"]), 4)
        for value in result["paired_differences"].values():
            for comparison in value.values():
                self.assertEqual(comparison["lpips"]["route_bootstrap_95pct"], [0., 0.])
        for changes in ({"evaluated_frame_indices": list(range(9))}, {"noise_sha256": "other"},
            {"condition_sha256": "other"}, {"prior_sha256": "other"}, {"observed_seed_sha256": "other"},
            {"standalone_inference_seconds_including_prior_encode": 2.1},
            {"prior_seed_max_abs_error": .03}, {"sampling_steps": 4}, {"prior_encode_seconds": float("nan")}):
            modified = copy.deepcopy(values)
            next(r for r in modified if r["mode"] == "t0_0.25").update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                summarize(modified, samples(), "lora500_scale0.01")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
