"""CPU control tests; no model/VAE inference and no CUDA initialization."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]
import torch
import evaluate_miniworld_condition_precision as run


def fixture():
    rows, reference = {}, []
    for index, sid in enumerate(run.FIXED_IDS):
        for offset in range(4):
            sample_id = sid[:-3] + f"{offset:03d}"
            rows[sample_id] = {"sample_id": sample_id, "route": f"route{index}",
                "recording_day": f"2018-01-{index + 1:02d}", "split": "val", "eval_partition": "dev"}
        reference.append({"sample_id": sid, "route": f"route{index}", "partition": "dev"})
    rows["sealed"] = {"sample_id": "sealed", "route": "sealed", "recording_day": "2018-03-01", "split": "val", "eval_partition": "test"}
    return {"data_rows": rows}, {"samples": reference}


def sample(sid=run.FIXED_IDS[0]):
    s = {key: None for key in run.observed_input.__globals__["OBSERVED_FIELDS"]}
    s.update(sample_id=sid, route="route0", recording_day="2018-01-01", partition="dev", split="val",
             initial_latent=torch.zeros(1, 48, 1, 16, 28), uve_features=torch.zeros(4, 384, 16, 28))
    s.update(rgb="FUTURE_RGB_SENTINEL", target_latents="FUTURE_LATENT_SENTINEL", future_pose="FUTURE_POSE_SENTINEL")
    return s


@contextmanager
def fake_backend():
    flags = {"global_fp32_precision": "none", "cuda_matmul_fp32_precision": "tf32",
             "cudnn_conv_fp32_precision": "tf32", "NVIDIA_TF32_OVERRIDE": None}
    with patch.object(run, "backend_flags", side_effect=lambda: dict(flags)), \
         patch.object(run, "set_matmul_precision", side_effect=lambda value: flags.update(cuda_matmul_fp32_precision=value)):
        yield flags


class PrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_context_restores_on_normal_return_and_exception(self):
        with fake_backend() as flags:
            original = dict(flags)
            for mode in run.PRECISIONS:
                with run.condition_precision(mode):
                    self.assertEqual(flags["cuda_matmul_fp32_precision"], "ieee" if mode == "condition_ieee" else "tf32")
                self.assertEqual(flags, original)
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                with run.condition_precision("condition_ieee"):
                    raise RuntimeError("fixture failure")
            self.assertEqual(flags, original)
            with self.assertRaises(ValueError):
                with run.condition_precision("global_ieee"):
                    pass

    def test_only_fixed_first_olddev_windows_are_selected(self):
        inv, reference = fixture()
        self.assertEqual(tuple(run.select_old_windows(inv, reference)), run.FIXED_IDS)
        for alteration in ("newdev", "test", "route"):
            changed = copy.deepcopy(reference)
            changed["samples"][0][{"newdev": "sample_id", "test": "partition", "route": "route"}[alteration]] = alteration
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                run.select_old_windows(inv, changed)

    def test_pair_builder_filters_future_and_restores_flags(self):
        calls = []
        with fake_backend() as flags:
            def build(source, **kwargs):
                self.assertNotIn("rgb", source); self.assertNotIn("target_latents", source); self.assertNotIn("future_pose", source)
                self.assertEqual((kwargs["rollout_frames"], kwargs["fps"], kwargs["units_per_meter"], kwargs["feature_mode"]), (3, 10., .01, "correct"))
                calls.append(flags["cuda_matmul_fp32_precision"])
                value = torch.ones(1, 3, 1105, 16, 28)
                if calls[-1] == "ieee": value[:, :, :720] *= .5
                return value, {"feature_mode": "correct", "units_per_meter": .01}
            with patch.object(run, "condition_for_motion", side_effect=build), patch.object(torch.cuda, "synchronize", side_effect=AssertionError("CPU tests must not use CUDA")):
                pair, records, diagnostic = run.build_pair(sample(), device="cpu")
            self.assertEqual(calls, ["tf32", "ieee"])
            self.assertEqual(flags["cuda_matmul_fp32_precision"], "tf32")
            self.assertTrue(diagnostic["uve_exact"]); self.assertFalse(diagnostic["pose_exact"])
            self.assertEqual(diagnostic["pose_max_abs"], .5)
            self.assertEqual(records["condition_ieee"]["construction_backend_flags"]["cuda_matmul_fp32_precision"], "ieee")
            self.assertEqual(run.model_condition(pair, "frozen_base", "default_cuda").shape[2], 720)
            self.assertIs(run.model_condition(pair, "incumbent1000", "default_cuda"), pair["default_cuda"])

    def test_condition_control_rejects_uve_mask_shape_and_nonfinite_changes(self):
        for alteration in ("uve", "mask", "shape", "nan", "dtype"):
            a = torch.ones(1, 3, 1105, 16, 28); b = a.clone()
            if alteration == "uve": b[:, :, 720] = 0
            elif alteration == "mask": b[:, :, -1] = 0
            elif alteration == "shape": b = b[:, :2]
            elif alteration == "nan": b[:, :, 0] = float("nan")
            else: b = b.double()
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                run.check_condition_pair(dict(zip(run.PRECISIONS, (a, b))))

    def test_schedule_finishes_all_baselines_before_lora_and_pairs_order(self):
        samples = [sample(sid) for sid in run.FIXED_IDS]; events = []
        run.run_schedule(samples, lambda model: events.append(("prepare", model)),
                         lambda s, m, p: events.append((s["sample_id"], m, p)))
        self.assertEqual(len(events), 27)
        self.assertEqual(events[0], ("prepare", "frozen_base"))
        self.assertEqual(events[9], ("prepare", "incumbent1000"))
        self.assertEqual(events[18], ("prepare", "lora500"))
        self.assertEqual([e[-1] for e in events[1:5]], ["default_cuda", "condition_ieee", "condition_ieee", "default_cuda"])
        samples[0]["partition"] = "test"
        with self.assertRaises(ValueError): run.run_schedule(samples, lambda _: None, lambda *args: None)

    def test_summary_pairs_per_route_not_unpaired_means(self):
        rows = []
        for i, sid in enumerate(run.FIXED_IDS):
            for model in run.MODELS:
                for precision in run.PRECISIONS:
                    delta = [-.1, .2, .3, .4][i] if precision == "condition_ieee" else 0
                    rows.append(dict(sample_id=sid, route=f"route{i}", model=model, precision=precision,
                        partition="dev", cohort="olddev4_fixed", noise_sha256=str(i),
                        evaluated_frame_indices=list(range(1, 9)), lpips=.2 + delta, ssim=.8 - delta, psnr_db=25 - delta))
        result = run.summarize(rows)
        self.assertAlmostEqual(result["summary"]["lora500"]["condition_ieee"]["lpips"], .4)
        self.assertEqual(len(result["condition_ieee_minus_default_cuda"]["lora500"]["lpips"]["per_route"]), 4)
        self.assertFalse(result["overall_passed"]); self.assertFalse(result["newdev_evaluated"])
        rows[-1]["noise_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "noise"): run.summarize(rows)

    def test_preflight_ancestry_fails_before_payload_loading(self):
        inv, ref = fixture()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory); (p / "diagnostics-v2").mkdir()
            (p / "diagnostics-v2/plan.json").write_text(json.dumps(ref))
            args = SimpleNamespace(run=p, data_run=p)
            with patch.object(run, "old_inventory", return_value=inv), patch.object(run, "training_inventory", return_value={}) as training, \
                 patch.object(run, "sha256", return_value="hash"), patch.object(run, "validate_candidate", side_effect=ValueError("ancestor overlap")), \
                 patch.object(run, "old_load_samples") as loader, patch.object(run, "MotionEngine") as engine:
                with self.assertRaisesRegex(ValueError, "ancestor overlap"): run.preflight(args)
                training.assert_called_once_with(p, partitions={"train"})
                loader.assert_not_called(); engine.assert_not_called()


if __name__ == "__main__":
    unittest.main()
