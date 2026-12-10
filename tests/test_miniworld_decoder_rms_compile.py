"""CPU-only contracts for local norm fusion and the unchanged causal decoder."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]
from miniworld.vae.wan22_vae import RMS_norm, WanVAE_
import benchmark_miniworld_decoder_rms_compile as bench


class TinyVAE:
    def __init__(self):
        self.model = WanVAE_(dim=2, dec_dim=2, z_dim=2, dim_mult=[1, 2, 4, 4],
            num_res_blocks=2, attn_scales=[], temperal_downsample=[False, True, True]).eval().requires_grad_(False)
        self.dtype = torch.bfloat16
        self.scale = [torch.zeros(2), torch.ones(2)]

    def decode_stream_begin(self): self.model.decode_stream_begin(self.scale)
    def decode_stream_end(self): self.model.decode_stream_end()


def identity_compiler(fn, **kwargs):
    assert kwargs == {"fullgraph": True, "dynamic": False, "options": {"triton.cudagraphs": False}}
    return fn


class RmsCompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_zero_new_graphs_cannot_pass_as_compiled_arm(self):
        for before, after in ((0, 0), (7, 7)):
            with self.assertRaisesRegex(RuntimeError, "captured no new graphs"):
                bench.require_cold_compilation("rms_silu_compile", before, after)
        bench.require_cold_compilation("rms_silu_compile", 7, 8)
        bench.require_cold_compilation("eager", 0, 0)

    def test_pure_function_matches_official_norm_silu_fp32_and_bf16(self):
        for dtype in (torch.float32, torch.bfloat16):
            for shape in ((1, 4, 1, 2, 3), (1, 4, 4, 4, 6)):
                norm = RMS_norm(4, images=False, bias=True).to(dtype=dtype)
                x = torch.randn(shape, dtype=dtype)
                actual = bench.rms_silu(x, norm.gamma, norm.bias, norm.scale, 1)
                expected = torch.nn.functional.silu(norm(x))
                self.assertTrue(torch.equal(actual, expected))

    def test_installs_exactly_29_pairs_preserves_all_state_and_restores(self):
        vae = TinyVAE(); model = vae.model
        state = {k: v.clone() for k, v in model.state_dict().items()}
        ids = {name: id(value) for name, value in model.named_parameters()}
        attention_norm = model.decoder.middle[1].norm
        with bench.fused_rms_silu(model, compiler=identity_compiler) as info:
            self.assertEqual(info["count"], 29)
            self.assertNotIn("forward", attention_norm.__dict__)
            self.assertEqual(ids, {name: id(value) for name, value in model.named_parameters()})
            self.assertEqual(set(state), set(model.state_dict()))
            self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in state.items()))
            self.assertEqual(len({x["norm"] for x in info["pairs"]}), 29)
        self.assertTrue(all("forward" not in value.__dict__ for value in model.modules()))

    def test_restores_original_forward_even_after_exception(self):
        vae = TinyVAE(); first = vae.model.decoder.middle[0].residual[0]
        custom = lambda x: x
        first.forward = custom
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with bench.fused_rms_silu(vae.model, compiler=identity_compiler):
                raise RuntimeError("deliberate")
        self.assertIs(first.forward, custom)

    def test_wrong_structure_or_inplace_activation_rejected(self):
        vae = TinyVAE()
        with self.assertRaisesRegex(ValueError, "Expected"):
            with bench.fused_rms_silu(vae.model, compiler=identity_compiler, expected_pairs=28): pass
        vae.model.decoder.head[1].inplace = True
        with self.assertRaisesRegex(ValueError, "non-inplace"):
            with bench.fused_rms_silu(vae.model, compiler=identity_compiler): pass

    def test_real_upstream_cache_2_plus_1_and_pixels_unchanged_by_wrapper(self):
        vae = TinyVAE(); latent = torch.randn(1, 2, 3, 2, 3)
        baseline, original_trace = bench.trace_decode(vae, latent)
        with bench.fused_rms_silu(vae.model, compiler=identity_compiler):
            candidate, candidate_trace = bench.trace_decode(vae, latent)
        self.assertTrue(np.array_equal(baseline, candidate))
        self.assertEqual(original_trace, candidate_trace)
        self.assertEqual([x["latent_range"] for x in original_trace["chunks"]], [[0, 2], [2, 3]])
        self.assertEqual([x["rgb_frames"] for x in original_trace["chunks"]], [5, 4])
        self.assertEqual([x["stream_frame_idx"] for x in original_trace["chunks"]], [2, 3])
        self.assertTrue(all(value is None for value in vae.model._feat_map))
        self.assertFalse(any(module._forward_pre_hooks for module in vae.model.modules()))

    def test_dynamo_fullgraph_cpu_capture_keeps_actual_stream_behavior(self):
        # Dynamo's eager backend checks capture/guards without compiling CUDA
        # kernels or claiming Inductor numeric/performance equivalence.
        calls = []
        def compiler(fn, **kwargs):
            calls.append(kwargs.copy())
            kwargs.pop("options")
            return torch.compile(fn, backend="eager", **kwargs)
        vae = TinyVAE(); latent = torch.randn(1, 2, 3, 2, 3)
        baseline, trace = bench.trace_decode(vae, latent)
        with torch._dynamo.config.patch(recompile_limit=64, accumulated_recompile_limit=256, suppress_errors=False):
            with bench.fused_rms_silu(vae.model, compiler=compiler):
                actual, actual_trace = bench.trace_decode(vae, latent)
        self.assertEqual(calls, [{"fullgraph": True, "dynamic": False, "options": {"triton.cudagraphs": False}}])
        self.assertTrue(np.array_equal(baseline, actual))
        self.assertEqual(trace, actual_trace)
        self.assertFalse(torch.cuda.is_initialized())

    def test_latent_scale_and_rng_unchanged_by_install_and_forward(self):
        vae = TinyVAE(); latent = torch.randn(1, 2, 3, 2, 3)
        scales = copy.deepcopy(vae.scale); state = torch.get_rng_state().clone()
        with bench.fused_rms_silu(vae.model, compiler=identity_compiler):
            bench.trace_decode(vae, latent)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(scales, vae.scale)))
        self.assertTrue(all(x.dtype == torch.float32 for x in vae.scale))


if __name__ == "__main__": unittest.main()
