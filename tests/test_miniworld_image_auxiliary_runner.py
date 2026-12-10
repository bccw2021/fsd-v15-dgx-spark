"""Check continuation state, not the image-loss implementation."""
import copy
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_miniworld_image_auxiliary as runner
from train_miniworld_lora import optimizer_for, validate_schedule


class ToyLoRA(torch.nn.Linear):
    def configuration(self): return {"rank": 2, "alpha": 2.}
    def get_extra_state(self): return self.configuration()
    def set_extra_state(self, state):
        if state != self.configuration(): raise ValueError("Wrong LoRA")


def same(left, right):
    if isinstance(left, torch.Tensor): return torch.equal(left, right)
    if isinstance(left, dict): return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)): return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


def parent_config():
    return {"step": 1024, "config": {"schema": "miniworld-static-prior-bridge-lora-v1",
        "loss_kind": "bridge", "rho": .5, "seed": 17, "windows": 1024,
        "lora_rank": 8, "lora_alpha": 8., "units_per_meter": .01,
        "task_policy": "alternating", "updates": 4096, "checkpoints": [1024, 2048, 4096]},
        "optimizer": {"state": {0: {"step": torch.tensor(1024.)}}}}


class ContinuationTests(unittest.TestCase):
    def test_parent_family_step_and_moment_guards(self):
        runner.validate_parent(parent_config())
        for key, value in (("loss_kind", "low_t"), ("rho", .25), ("windows", 16), ("seed", 18)):
            state = parent_config(); state["config"][key] = value
            with self.assertRaises(ValueError): runner.validate_parent(state)
        for step in (0, 1023, 2048):
            state = parent_config(); state["step"] = step
            with self.assertRaises(ValueError): runner.validate_parent(state)
        for moments in ({}, {0: {"step": torch.tensor(0.)}}, {0: {"step": torch.tensor(1023.)}}):
            state = parent_config(); state["optimizer"]["state"] = moments
            with self.assertRaises(ValueError): runner.validate_parent(state)

    def test_global_schedule_retains_parent_boundary(self):
        self.assertEqual(validate_schedule(4096, [1024, 2048, 4096], 2048, 1024), 2048)
        self.assertEqual(validate_schedule(4096, [1024, 2048, 4096], 4096, 2048), 4096)
        with self.assertRaises(ValueError): validate_schedule(4096, [2048, 4096], 2048, 1024)

    def test_inherit_preserves_adam_and_next_update(self):
        torch.manual_seed(17); random.seed(17); np.random.seed(17)
        first_uve, first_lora = torch.nn.Linear(2, 2), ToyLoRA(2, 2)
        first_opt = optimizer_for(first_uve, first_lora)
        x = torch.tensor([[.2, .7], [.8, -.3]])
        def update(uve, lora, opt):
            opt.zero_grad(set_to_none=True)
            loss = (uve(x) + lora(x)).square().mean()
            loss.backward(); opt.step()
        for _ in range(3): update(first_uve, first_lora, first_opt)
        name, keys, position, has_gauss, cached = np.random.get_state()
        state = copy.deepcopy({"adapter": first_uve.state_dict(), "lora": first_lora.state_dict(),
            "lora_configuration": first_lora.configuration(), "optimizer": first_opt.state_dict(),
            "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.tensor([17], dtype=torch.uint8),
            "python_rng_state": random.getstate(), "numpy_rng_state": {"name": name,
                "keys": keys.tolist(), "position": position, "has_gauss": has_gauss, "cached_gaussian": cached}})
        expected = (torch.rand(3), random.random(), np.random.random())
        second_uve, second_lora = torch.nn.Linear(2, 2), ToyLoRA(2, 2)
        second_opt = optimizer_for(second_uve, second_lora)
        with patch("torch.cuda.set_rng_state") as cuda_restore:
            runner.inherit_parent(second_uve, second_lora, second_opt, state)
        self.assertTrue(same(first_uve.state_dict(), second_uve.state_dict()))
        self.assertTrue(same(first_lora.state_dict(), second_lora.state_dict()))
        self.assertTrue(same(first_opt.state_dict(), second_opt.state_dict()))
        actual = (torch.rand(3), random.random(), np.random.random())
        self.assertTrue(same(actual, expected))
        self.assertTrue(torch.equal(cuda_restore.call_args.args[0], state["cuda_rng_state"]))
        update(first_uve, first_lora, first_opt); update(second_uve, second_lora, second_opt)
        self.assertTrue(same(first_uve.state_dict(), second_uve.state_dict()))
        self.assertTrue(same(first_lora.state_dict(), second_lora.state_dict()))
        self.assertTrue(same(first_opt.state_dict(), second_opt.state_dict()))


if __name__ == "__main__": unittest.main()
