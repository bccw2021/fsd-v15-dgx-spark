"""CPU checks of causal condition controls; synthetic inputs are not benchmarks."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]

import torch
from torch import nn

from miniworld_conditioned import PoseWithUVE
from miniworld_experiment_condition import (condition_for_expanded, deterministic_donors,
                                           feature_diagnostics, validate_donor)


def sample(sample_id="a", route="car|2018-01-01--12-00-00", partition="dev", split="val", seed=7):
    generator = torch.Generator().manual_seed(seed)
    return {"sample_id": sample_id, "route": route, "split": split, "partition": partition,
            "initial_latent": torch.randn(1, 48, 1, 2, 3, generator=generator),
            "intrinsic": torch.tensor([[40., 0., 24.], [0., 40., 16.], [0., 0., 1.]]),
            "uve_features": torch.randn(4, 384, 2, 3, generator=generator),
            "history_timestamp_s": torch.tensor([1., 1.1, 1.2, 1.3], dtype=torch.float64),
            "cutoff_timestamp_s": 1.3,
            "rgb": torch.zeros(9, 32, 48, 3, dtype=torch.uint8),
            "target_latents": torch.zeros(1, 48, 3, 2, 3),
            "future_xy_m": torch.zeros(8, 2), "future_dt_s": torch.arange(8) * .5}


class NoFutureReads(dict):
    def __getitem__(self, name):
        if name in {"rgb", "target_latents", "future_xy_m", "future_dt_s", "future_pose", "timestamp_s"}:
            raise AssertionError(f"Future field was accessed: {name}")
        return super().__getitem__(name)


def condition(value, **kwargs):
    return condition_for_expanded(value, rollout_frames=3, device="cpu", **kwargs)


class ExperimentConditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_future_values_shapes_and_presence_cannot_change_condition(self):
        current = sample()
        expected = condition(current)
        mutated = copy.deepcopy(current)
        mutated["rgb"] = torch.ones(99, 7, 13, 3)
        mutated["target_latents"] = torch.full((6, 7, 23, 41, 71), float("nan"))
        mutated["future_xy_m"] = torch.full((8, 2), 1e9)
        mutated["future_dt_s"] = torch.full((8,), -1.)
        mutated["future_pose"] = object()
        # Initial latent *shape* matters, its content is supplied to the sampler
        # independently and must not become part of the feature/ray condition.
        mutated["initial_latent"].fill_(999)
        actual = condition(NoFutureReads(mutated))
        self.assertTrue(torch.equal(expected, actual))
        for name in ("rgb", "target_latents", "future_xy_m", "future_dt_s"):
            del mutated[name]
        self.assertTrue(torch.equal(condition(mutated), expected))
        longer = condition_for_expanded(mutated, rollout_frames=5, device="cpu")
        self.assertEqual(tuple(longer.shape), (1, 5, 1105, 2, 3))

    def test_donors_are_order_independent_route_isolated_and_day_preferred(self):
        pool = [sample("a", "car|2018-01-01--10-00-00"),
                sample("b", "car|2018-01-01--11-00-00"),
                sample("c", "car|2018-01-02--10-00-00"),
                sample("d", "car|2018-01-03--10-00-00", partition="test"),
                sample("e", "car|2018-01-04--10-00-00", partition="test")]
        mapping = deterministic_donors(pool)
        self.assertEqual(mapping, deterministic_donors(list(reversed(pool))))
        self.assertEqual(mapping["a"], "c")
        self.assertEqual(mapping["b"], "c")
        self.assertEqual(mapping["d"], "e")
        self.assertEqual(mapping["e"], "d")
        by_id = {item["sample_id"]: item for item in pool}
        for own, donor in mapping.items():
            validate_donor(by_id[own], by_id[donor])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            deterministic_donors([pool[0], pool[0]])
        with self.assertRaisesRegex(ValueError, "No different-route"):
            deterministic_donors([pool[0]])

    def test_donor_guards_prevent_partition_leakage(self):
        own = sample()
        same_route = sample("b")
        with self.assertRaisesRegex(ValueError, "different route"):
            condition(own, mode="wrong", donor=same_route)
        for change in ({"partition": "test"}, {"split": "train"}):
            other = sample("b", "other", seed=8)
            other.update(change)
            with self.assertRaisesRegex(ValueError, "same split and partition"):
                condition(own, mode="wrong", donor=other)
        other = sample("b", "other", seed=8)
        other["eval_partition"] = "test"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            condition(own, mode="wrong", donor=other)
        # New manifests may carry only eval_partition; it must mean the same.
        other["eval_partition"] = other.pop("partition")
        condition(own, mode="wrong", donor=other)

    def test_wrong_features_keep_recipient_rays_and_ignore_donor_targets(self):
        own, other = sample(), sample("b", "other", seed=19)
        actual = condition(own, mode="wrong", donor=NoFutureReads(other))
        expected = condition(own)
        self.assertTrue(torch.equal(actual[:, :, :720], expected[:, :, :720]))
        self.assertFalse(torch.equal(actual[:, :, 720:-1], expected[:, :, 720:-1]))
        self.assertTrue(torch.equal(actual[0, 0, 720:-1], other["uve_features"][-1]))
        other["intrinsic"] = None
        other["initial_latent"] = None
        self.assertTrue(torch.equal(actual, condition(own, mode="wrong", donor=NoFutureReads(other))))

    def test_zero_validity_disables_a_trained_adapter_exactly(self):
        torch.manual_seed(4)
        pose = nn.Module()
        pose.patchify = nn.Conv2d(720, 8, 1)
        pose.res_mlp = nn.Sequential(nn.Linear(8, 8), nn.SiLU(), nn.Linear(8, 8))
        pose.to_mod = nn.Linear(8, 48)
        adapted = PoseWithUVE(pose, bottleneck=4)
        with torch.no_grad():
            adapted.uve_conditioner.output_proj.weight.normal_(std=.1)
            adapted.uve_conditioner.output_proj.bias.fill_(.4)
        own = sample()
        plain, zero, correct = (condition(own, mode=mode) for mode in ("none", "zero", "correct"))
        with torch.no_grad():
            expected = adapted(plain, 1, 3)
            disabled = adapted(zero, 1, 3)
            enabled = adapted(correct, 1, 3)
        self.assertTrue(torch.equal(expected, disabled))
        self.assertGreater(float((enabled - expected).abs().max()), .01)
        self.assertEqual(torch.count_nonzero(zero[:, :, 720:]), 0)
        del own["uve_features"]
        self.assertTrue(torch.equal(zero, condition(own, mode="zero")))

    def test_invalid_history_is_rejected_before_sampling(self):
        for times in ([1., 1.1, 1.2, 1.4], [1., 1.2, 1.1, 1.3], [1., 1.1, 1.2, 1.2], [1., 1.1, 1.2, float("nan")]):
            own = sample()
            own["history_timestamp_s"] = torch.tensor(times, dtype=torch.float64)
            with self.assertRaises(ValueError):
                condition(own)
        own = sample()
        own["uve_features"][0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            condition(own)
        with self.assertRaisesRegex(ValueError, "explicit donor"):
            condition(sample(), mode="wrong")

    def test_feature_diagnostics_measure_changes_after_adapter_normalization(self):
        own, other = sample(), sample("b", "other", seed=19)
        report = feature_diagnostics(own, other)
        self.assertGreater(report["last_to_donor"]["rms"], .1)
        self.assertGreater(report["last_to_donor"]["token_layernorm_rms"], .1)
        other["uve_features"] = own["uve_features"] + 10
        shifted = feature_diagnostics(own, other)["last_to_donor"]
        self.assertAlmostEqual(shifted["rms"], 10, places=5)
        self.assertLess(shifted["token_layernorm_rms"], 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
