"""Check inference folding isolation, restoration and explicit rounding limits."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import torch
from torch import nn
from miniworld_lora import LoRALinear, LowRankDelta
from miniworld_lora_inference import merged_attention_inference


def network():
    net = nn.Module()
    block = nn.Module(); block.attn = nn.Module()
    for field, output in (("qkv", 21), ("proj", 7)):
        base = nn.Linear(7, output)
        delta = LowRankDelta(7, output, 3, 3.)
        with torch.no_grad(): delta.B.normal_(std=.07)
        setattr(block.attn, field, LoRALinear(base, delta))
    net.blocks = nn.ModuleList([block])
    return net.eval()


class MergedInferenceTests(unittest.TestCase):
    def test_fp32_algebra_and_restoration_preserve_weights_identity_rng(self):
        torch.manual_seed(14); net = network(); x = torch.randn(2, 5, 7)
        original = net.blocks[0].attn.qkv
        before = {name: (id(p), p.clone(), p.requires_grad, p._version)
                  for name, p in net.named_parameters()}
        with torch.no_grad():
            expected = original(x)
            rng = torch.get_rng_state().clone()
            precision = torch.backends.cuda.matmul.fp32_precision
            with merged_attention_inference(net) as meta:
                self.assertIsInstance(net.blocks[0].attn.qkv, nn.Linear)
                self.assertEqual(meta['count'], 2)
                self.assertFalse(meta['rounding_equivalent_under_bf16_autocast'])
                self.assertEqual(torch.backends.cuda.matmul.fp32_precision, precision)
                torch.testing.assert_close(net.blocks[0].attn.qkv(x), expected, atol=3e-7, rtol=1e-5)
                self.assertFalse(any(p.requires_grad for p in net.parameters()))
            self.assertIs(net.blocks[0].attn.qkv, original)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, p in net.named_parameters():
            identity, value, grad, version = before[name]
            self.assertEqual(id(p), identity); self.assertEqual(p.requires_grad, grad)
            self.assertEqual(p._version, version)
            torch.testing.assert_close(p, value, rtol=0, atol=0)

    def test_exception_restores_original_modules(self):
        net = network(); original = net.blocks[0].attn.qkv
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'disposable'):
            with merged_attention_inference(net): raise RuntimeError('disposable')
        self.assertIs(net.blocks[0].attn.qkv, original)

    def test_inference_only_and_nested_rejection(self):
        net = network()
        with self.assertRaisesRegex(ValueError, 'inference-only'):
            with merged_attention_inference(net): pass
        with torch.no_grad():
            net.train()
            with self.assertRaisesRegex(ValueError, 'inference-only'):
                with merged_attention_inference(net): pass
            net.eval()
            with merged_attention_inference(net):
                with self.assertRaisesRegex(ValueError, 'unmerged LoRA'):
                    with merged_attention_inference(net): pass

    def test_bad_target_rejected_before_any_replacement(self):
        net = network(); original = net.blocks[0].attn.qkv
        with torch.no_grad():
            net.blocks[0].attn.proj.lora.B[0, 0] = float('nan')
            with self.assertRaisesRegex(ValueError, 'finite FP32'):
                with merged_attention_inference(net): pass
        self.assertIs(net.blocks[0].attn.qkv, original)


if __name__ == '__main__': unittest.main()
