"""Real tiny MiniWorld CPU exactness and reversible cache scope."""
from pathlib import Path
import sys
from types import MethodType
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld')]
from miniworld.miniworld import MiniWorldModel
from miniworld_causal_training import forward_causal_prefix
from miniworld_rope_cache import cached_two_frame_rope, _tensor_identity


def tiny():
    torch.manual_seed(17)
    net = MiniWorldModel(in_channels=4, hidden_size=72, cond_dim=6, depth=2, num_heads=6,
        patch_size=1, input_size=(2, 3), num_frames=3, cond_per_token=True, adaln_lora_dim=12).eval()
    # Avoid an all-zero output making whole-prefix exactness vacuous.
    with torch.no_grad():
        net.final_layer.linear.weight.normal_(std=.05)
        net.shared_mod[-1].weight.normal_(std=.02)
        net.pose_encoder.to_mod.weight.normal_(std=.02)
    return net


class RopeCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_actual_qk_and_two_full_prefix_outputs_are_bitexact(self):
        net = tiny(); before = _tensor_identity(net)
        x = torch.randn(1, 4, 3, 2, 3); cond = torch.randn(1, 3, 6, 2, 3)
        outputs = []; hook = net.feat_rope.register_forward_hook(lambda _, args, result: outputs.append(result.clone()))
        def run():
            out = []
            with torch.no_grad():
                for frames in (2, 3):
                    t = torch.zeros(1, frames); t[:, -1] = .5
                    out.append(forward_causal_prefix(net, x[:, :, :frames], t, cond[:, :frames]))
            return out
        try:
            original = run(); qk = list(outputs); outputs.clear(); rng = torch.get_rng_state().clone()
            with cached_two_frame_rope(net) as info: cached = run()
            self.assertEqual(len(qk), 8); self.assertEqual(len(outputs), 8)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(qk, outputs)))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(original, cached)))
            self.assertTrue(all(torch.count_nonzero(x) > 0 for x in cached))
            self.assertEqual(info['cache_hits'], 4); self.assertEqual(info['delegated_calls'], 4)
            self.assertFalse(info['table_build_autocast_enabled']); self.assertEqual(info['table_build_autocast_dtype'], 'torch.bfloat16')
            self.assertTrue(info['restored']); self.assertTrue(info['model_tensors_unchanged'])
            self.assertEqual(_tensor_identity(net), before); self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        finally: hook.remove()

    def test_only_actual_two_frame_original_is_built_and_other_keys_delegate(self):
        net = tiny(); rope = net.feat_rope; original = rope._get_freqs; calls = []
        def observed(self, frames, device, start_frame=0):
            calls.append((frames, str(device), start_frame))
            if str(device) == 'cuda': return ('delegated-unindexed-cuda',)
            return original(frames, device, start_frame=start_frame)
        rope._get_freqs = MethodType(observed, rope); existing = rope.__dict__['_get_freqs']
        # Deliberately make a three-frame slice unsuitable; cache must rebuild2.
        with torch.no_grad(): rope.freqs_cos.fill_(123)
        expected = original(2, torch.device('cpu'), 0)
        with cached_two_frame_rope(net, device='cpu') as info:
            first = rope._get_freqs(2, torch.device('cpu')); second = rope._get_freqs(2, 'cpu', 0)
            self.assertIs(first[0], second[0]); self.assertTrue(torch.equal(first[0], expected[0]))
            self.assertFalse(torch.equal(first[0], rope.freqs_cos[:12]))
            self.assertIs(rope._get_freqs(3, 'cpu')[0], rope.freqs_cos)
            offset = rope._get_freqs(2, 'cpu', 1); self.assertTrue(torch.equal(offset[0], original(2, 'cpu', 1)[0]))
            other = rope._get_freqs(1, 'cpu'); self.assertTrue(torch.equal(other[0], original(1, 'cpu')[0]))
            self.assertEqual(rope._get_freqs(2, 'cuda'), ('delegated-unindexed-cuda',))
        self.assertIs(rope.__dict__['_get_freqs'], existing)
        self.assertEqual(calls, [(2, 'cpu', 0), (3, 'cpu', 0), (2, 'cpu', 1), (1, 'cpu', 0), (2, 'cuda', 0)])
        self.assertEqual(info['original_two_frame_build_calls'], 1); self.assertEqual(info['cache_hits'], 2)

    def test_exception_restores_original_override_and_all_parameter_objects(self):
        net = tiny(); before = _tensor_identity(net)
        self.assertNotIn('_get_freqs', net.feat_rope.__dict__)
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with cached_two_frame_rope(net) as info: raise RuntimeError('intentional')
        self.assertNotIn('_get_freqs', net.feat_rope.__dict__); self.assertTrue(info['restored'])
        self.assertEqual(_tensor_identity(net), before)
        with cached_two_frame_rope(net):
            with self.assertRaises(ValueError):
                with cached_two_frame_rope(net): pass
        self.assertEqual(_tensor_identity(net), before)

    def test_invalid_training_device_or_mutation_is_rejected_and_restored(self):
        net = tiny().train()
        with self.assertRaises(ValueError):
            with cached_two_frame_rope(net): pass
        net.eval()
        with patch.object(torch.cuda, 'init', side_effect=AssertionError('No CUDA')):
            with self.assertRaises(ValueError):
                with cached_two_frame_rope(net, device='cuda'): pass
        with self.assertRaisesRegex(RuntimeError, 'mutation'):
            with cached_two_frame_rope(net):
                with torch.no_grad(): net.feat_rope.base_freqs_t.add_(1)
        self.assertNotIn('_get_freqs', net.feat_rope.__dict__)
        self.assertFalse(torch.cuda.is_initialized())

    def test_inference_mode_context_keeps_ordinary_immutable_cache_tensors(self):
        net = tiny(); q = torch.randn(1, 6, 12, 12)
        with torch.inference_mode():
            expected = net.feat_rope(q, num_frames_override=2)
            with cached_two_frame_rope(net) as info:
                actual = net.feat_rope(q, num_frames_override=2)
            self.assertTrue(torch.equal(expected, actual)); self.assertTrue(info['cached_tables_unchanged'])
        self.assertNotIn('_get_freqs', net.feat_rope.__dict__)


if __name__ == '__main__': unittest.main(verbosity=2)
