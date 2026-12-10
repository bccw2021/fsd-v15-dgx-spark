"""Tiny actual UVE/LoRA capture, prefix identity and reversible CPU contracts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]
import torch
import miniworld_deterministic_residual as residual
from miniworld_causal_training import forward_causal_prefix
from miniworld_compiled_residual_forward import compiled_residual_forward


def fixture():
    from miniworld.miniworld import MiniWorldModel
    from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition
    from miniworld_lora import inject_attention_lora
    torch.manual_seed(275)
    net = MiniWorldModel(in_channels=4, hidden_size=32, cond_dim=8, depth=2, num_heads=4,
        patch_size=1, input_size=(2, 2), num_frames=3, cond_per_token=True,
        cond_dropout_prob=0., adaln_lora_dim=8, use_checkpoint=False)
    inject_uve_conditioner(net, feature_channels=7, bottleneck=8)
    inject_attention_lora(net, rank=8, alpha=8)
    with torch.no_grad():
        for name, parameter in net.named_parameters():
            if "norm" in name and name.endswith("weight"): parameter.fill_(1)
            else: parameter.normal_(std=.08)
    net.eval()
    condition = pack_spatial_condition(torch.randn(1, 3, 8, 2, 2),
        torch.randn(1, 3, 7, 2, 2), torch.ones(1, 3, 1, 2, 2))
    return net, torch.randn(1, 4, 1, 2, 2), condition, torch.randn(1, 4, 3, 2, 2)


class CompiledResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_actual_aot_eager_two_shapes_rollout_parity_and_steady_graphs(self):
        net, seed, condition, prior = fixture()
        before = {k: v.clone() for k, v in net.state_dict().items() if isinstance(v, torch.Tensor)}
        rng = torch.get_rng_state().clone()
        with torch.inference_mode():
            expected, _ = residual.deterministic_residual_rollout(net, seed, condition, prior, device="cpu")
        with compiled_residual_forward(net, backend="aot_eager") as meta:
            with torch.inference_mode():
                actual, diag = residual.deterministic_residual_rollout(net, seed, condition, prior, device="cpu")
                again, _ = residual.deterministic_residual_rollout(net, seed, condition, prior, device="cpu")
            with self.assertRaisesRegex(ValueError, "context changed"):
                residual.deterministic_residual_rollout(net, seed, condition, prior, device="cpu")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(actual, again)); self.assertTrue(torch.equal(actual[:, :, :1], seed))
        self.assertEqual(diag["model_forward_calls"], 2)
        self.assertEqual([v["frames"] for v in meta["calls"]], [2, 3, 2, 3])
        self.assertEqual([v["first_shape_call"] for v in meta["calls"]], [True, True, False, False])
        self.assertEqual([v["new_graphs"] for v in meta["calls"]], [1, 1, 0, 0])
        self.assertTrue(meta["restored"] and meta["model_tensors_unchanged"])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, value in before.items(): self.assertTrue(torch.equal(net.state_dict()[name], value), name)
        self.assertFalse(torch.cuda.is_initialized())

    def test_only_tensor_forward_compiled_original_finite_checks_remain(self):
        net, seed, condition, prior = fixture(); captures = []
        def backend(graph, inputs):
            captures.append(graph)
            return lambda *args: tuple(torch.full_like(v, float("nan")) for v in graph(*args))
        with self.assertRaisesRegex(ValueError, "nonfinite prefix velocity"):
            with compiled_residual_forward(net, backend=backend) as meta:
                residual.deterministic_residual_rollout(net, seed, condition, prior, device="cpu")
        self.assertEqual(len(captures), 1)
        self.assertFalse(any("isfinite" in str(n.target) for n in captures[0].graph.nodes))
        self.assertTrue(meta["restored"])
        self.assertIs(residual.forward_causal_prefix, forward_causal_prefix)

    def test_guards_and_exception_restore_without_compilation(self):
        net, seed, condition, prior = fixture(); x = torch.cat([seed, prior[:, :, 1:2]], 2)
        t = torch.tensor([[0., .5]])
        original = residual.forward_causal_prefix
        config = (torch._dynamo.config.recompile_limit, torch._dynamo.config.accumulated_recompile_limit,
                  torch._dynamo.config.suppress_errors)
        with compiled_residual_forward(net, backend="eager") as meta:
            with self.assertRaisesRegex(ValueError, "gradients disabled"):
                residual.forward_causal_prefix(net, x, t, condition[:, :2])
            with torch.no_grad(), self.assertRaisesRegex(ValueError, "bound net"):
                residual.forward_causal_prefix(object(), x, t, condition[:, :2])
            with self.assertRaisesRegex(ValueError, "override"):
                with compiled_residual_forward(net): pass
        self.assertIs(residual.forward_causal_prefix, original)
        self.assertEqual(config, (torch._dynamo.config.recompile_limit,
            torch._dynamo.config.accumulated_recompile_limit, torch._dynamo.config.suppress_errors))
        with patch.object(torch, "compile", return_value=lambda *args: (_ for _ in ()).throw(RuntimeError("probe"))):
            with self.assertRaisesRegex(RuntimeError, "probe"):
                with compiled_residual_forward(net) as failed, torch.no_grad():
                    residual.forward_causal_prefix(net, x, t, condition[:, :2])
        self.assertTrue(failed["restored"]); self.assertEqual(failed["calls"][0]["status"], "failed")
        self.assertIs(residual.forward_causal_prefix, original)
        net.use_checkpoint = True
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            with compiled_residual_forward(net): pass

    def test_model_mutation_and_rope_cache_rejected(self):
        net, *_ = fixture()
        with self.assertRaisesRegex(RuntimeError, "tensor identity/version"):
            with compiled_residual_forward(net, backend="eager"), torch.no_grad():
                next(net.parameters()).add_(1)
        self.assertIs(residual.forward_causal_prefix, forward_causal_prefix)
        from miniworld_rope_cache_v2 import cached_two_frame_rope
        with cached_two_frame_rope(net):
            with self.assertRaisesRegex(ValueError, "original RoPE"):
                with compiled_residual_forward(net): pass

    def test_actual_merged_attention_context_is_rejected(self):
        net, *_ = fixture()
        from miniworld_lora_inference import merged_attention_inference
        with torch.no_grad(), merged_attention_inference(net):
            with self.assertRaisesRegex(ValueError, "unmerged LoRALinear"):
                with compiled_residual_forward(net): pass
        self.assertIs(residual.forward_causal_prefix, forward_causal_prefix)


if __name__ == "__main__": unittest.main(verbosity=2)
