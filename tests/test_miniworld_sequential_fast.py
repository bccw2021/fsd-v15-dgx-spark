"""CPU exact equivalence for the single terminal-KV omission optimization."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]
import torch
from miniworld.miniworld import MiniWorldModel
from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition
from miniworld_lora import inject_attention_lora
from miniworld_sequential import sample_sequential
from miniworld_sequential_fast import sample_sequential_fast


def model():
    torch.manual_seed(123)
    net = MiniWorldModel(in_channels=4, hidden_size=32, cond_dim=8, depth=2,
        num_heads=4, patch_size=1, input_size=(2, 3), num_frames=5,
        cond_per_token=True, cond_dropout_prob=0., adaln_lora_dim=8)
    with torch.no_grad():
        for name, parameter in net.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.fill_(1.)
            else:
                parameter.normal_(std=.08)
    uve = inject_uve_conditioner(net, feature_channels=7, bottleneck=8)
    lora = inject_attention_lora(net, rank=8)
    with torch.no_grad():
        uve.output_proj.weight.normal_(std=.04)
        for delta in lora.adapters.values():
            delta.B.normal_(std=.02)
    return net.eval()


def tensors(frames):
    generator = torch.Generator().manual_seed(901)
    initial = torch.randn(1, 4, 1, 2, 3, generator=generator)
    noise = torch.randn(1, 4, frames, 2, 3, generator=generator)
    condition = pack_spatial_condition(
        torch.randn(1, frames, 8, 2, 3, generator=generator),
        torch.randn(1, frames, 7, 2, 3, generator=generator),
        torch.ones(1, frames, 1, 2, 3))
    return initial, noise, condition


def semantic_record(record):
    return {key: value for key, value in record.items()
            if key not in {"chunk_seconds", "complete_seconds"}}


class RecordingNet(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.calls = []
        self.eval()

    def forward_with_cache(self, x, t, y, **kwargs):
        past = kwargs["past_kv_list"]
        self.calls.append({"x": x.clone(), "t": t.clone(), "y": y.clone(),
            "past": None if past is None else [(k.clone(), v.clone()) for k, v in past],
            "offset": kwargs["current_position_offset"], "return_kv": kwargs["return_kv"],
            "drop": kwargs["cond_drop"].clone()})
        return self.net.forward_with_cache(x, t, y, **kwargs)


class FastSequentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_exact(self, a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def assert_calls_equal(self, left, right):
        self.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            for key in ("x", "t", "y", "drop"):
                self.assert_exact(a[key], b[key])
            self.assertEqual(a["offset"], b["offset"])
            self.assertEqual(a["return_kv"], b["return_kv"])
            if a["past"] is None:
                self.assertIsNone(b["past"])
            else:
                self.assertEqual(len(a["past"]), len(b["past"]))
                for akv, bkv in zip(a["past"], b["past"]):
                    for x, y in zip(akv, bkv):
                        self.assert_exact(x, y)

    def check_case(self, frames, cfg, use_cache, chunk_size=2, autocast=False):
        initial, noise, condition = tensors(frames)
        originals = [value.clone() for value in (initial, noise, condition)]
        net = RecordingNet(model())
        reference_chunks, fast_chunks = [], []
        def callback(store):
            def receive(latent, record):
                store.append((latent.clone(), semantic_record(record)))
                # Sampler callbacks receive copies, not mutable sampler state.
                latent.fill_(123)
                record["latent_start"] = -9
            return receive
        options = dict(steps=3, cfg_scale=cfg, use_cache=use_cache,
                       chunk_size=chunk_size, timestep_shift=2.667, noise=noise)
        global_rng = torch.get_rng_state().clone()
        generator = torch.Generator().manual_seed(77)
        generator_before = generator.get_state().clone()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            reference = sample_sequential(net, initial, condition, generator=generator,
                on_chunk=callback(reference_chunks), **options)
            calls = net.calls
            net.calls = []
            actual = sample_sequential_fast(net, initial, condition, generator=generator,
                on_chunk=callback(fast_chunks), **options)
        self.assert_exact(actual.latents, reference.latents)
        self.assert_exact(actual.latents[:, :, :1], initial)
        self.assertTrue(torch.isfinite(actual.latents).all())
        self.assert_exact(torch.get_rng_state(), global_rng)
        self.assert_exact(generator.get_state(), generator_before)
        self.assertEqual(len(reference_chunks), len(fast_chunks))
        for left, right in zip(reference_chunks, fast_chunks):
            self.assert_exact(left[0], right[0])
            self.assertEqual(left[1], right[1])
        self.assertEqual([semantic_record(r) for r in actual.metadata["chunks"]],
                         [semantic_record(r) for r in reference.metadata["chunks"]])
        removed = (1 if cfg == 1. else 2) if use_cache else 0
        self.assert_calls_equal(calls[:-removed] if removed else calls, net.calls)
        if removed:
            self.assertTrue(all(row["return_kv"] for row in calls[-removed:]))
            self.assertTrue(all(torch.equal(row["t"], torch.zeros_like(row["t"]))
                                for row in calls[-removed:]))
        self.assertEqual(actual.metadata["model_forward_calls"], len(net.calls))
        self.assertEqual(actual.metadata["reference_model_forward_calls"], len(calls))
        self.assertEqual(actual.metadata["elided_terminal_forward_calls"], removed)
        self.assertEqual(actual.metadata["terminal_kv_commit_skipped"], use_cache)
        self.assertFalse(actual.metadata["matches_upstream_async"])
        for value, original in zip((initial, noise, condition), originals):
            self.assert_exact(value, original)

    def test_real_upstream_UVE_LoRA_full_matrix_exact_latents_KV_callbacks_and_rng(self):
        for frames in (1, 2, 3, 5):
            for cfg in (1., 1.7):
                for use_cache in (True, False):
                    with self.subTest(frames=frames, cfg=cfg, use_cache=use_cache):
                        self.check_case(frames, cfg, use_cache)

    def test_seed_only_chunk_is_committed_when_later_chunks_need_it(self):
        for frames in (1, 2, 3, 5):
            with self.subTest(frames=frames):
                self.check_case(frames, 1.7, True, chunk_size=1)

    def test_larger_chunks_and_BF16_preserve_exact_outputs(self):
        for cfg in (1., 1.7):
            for use_cache in (True, False):
                with self.subTest(cfg=cfg, use_cache=use_cache):
                    self.check_case(5, cfg, use_cache, chunk_size=3, autocast=True)

    def test_generated_noise_advances_local_or_global_rng_identically(self):
        net = model()
        initial, _, condition = tensors(5)
        for local_generator in (True, False):
            with self.subTest(local_generator=local_generator):
                torch.manual_seed(101)
                before_global = torch.get_rng_state().clone()
                reference_generator = torch.Generator().manual_seed(42) if local_generator else None
                fast_generator = torch.Generator().manual_seed(42) if local_generator else None
                kwargs = dict(steps=2, cfg_scale=1.7, timestep_shift=2.667)
                expected = sample_sequential(net, initial, condition,
                    generator=reference_generator, **kwargs)
                after_reference = torch.get_rng_state().clone()
                torch.set_rng_state(before_global)
                actual = sample_sequential_fast(net, initial, condition,
                    generator=fast_generator, **kwargs)
                self.assert_exact(actual.latents, expected.latents)
                self.assert_exact(torch.get_rng_state(), after_reference)
                if local_generator:
                    self.assert_exact(reference_generator.get_state(), fast_generator.get_state())
                    self.assert_exact(torch.get_rng_state(), before_global)

    def test_condition_snapshot_remains_fixed_if_caller_mutates_its_tensor(self):
        net = model()
        initial, noise, condition = tensors(5)
        original = condition.clone()
        expected = sample_sequential(net, initial, original, noise=noise, steps=2)
        def mutate_source(latent, record):
            condition.fill_(float("nan"))
        actual = sample_sequential_fast(net, initial, condition, noise=noise,
            steps=2, on_chunk=mutate_source)
        self.assert_exact(actual.latents, expected.latents)

    def test_original_input_guards_preserved(self):
        net = model()
        initial, noise, condition = tensors(3)
        cases = [dict(steps=0), dict(chunk_size=0), dict(timestep_shift=0),
                 dict(cfg_scale=float("nan")), dict(cfg_scale=float("inf")),
                 dict(timestep_shift=float("inf")), dict(noise=noise[:, :, :2])]
        for options in cases:
            kwargs = dict(steps=2, noise=noise)
            kwargs.update(options)
            for sampler in (sample_sequential, sample_sequential_fast):
                with self.subTest(sampler=sampler.__name__, options=options):
                    with self.assertRaises(ValueError):
                        sampler(net, initial, condition, **kwargs)
        for sampler in (sample_sequential, sample_sequential_fast):
            for bad_initial, bad_condition in ((initial[:, :, 0], condition),
                (initial.expand(-1, -1, 2, -1, -1), condition),
                (initial, condition[:, 0]), (initial, condition[:, :0]),
                (initial, condition[..., :1])):
                with self.assertRaises(ValueError):
                    sampler(net, bad_initial, bad_condition, steps=2)
            with self.assertRaisesRegex(ValueError, "eval"):
                sampler(net.train(), initial, condition, steps=2)
            net.eval()


if __name__ == "__main__":
    unittest.main(verbosity=2)
