"""CPU schedule, method switching and gate contracts for the GPU-only runner."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld')]
import benchmark_miniworld_rope_cached_residual_v2 as bench
from miniworld_rope_cache_v2 import cached_two_frame_rope
from test_miniworld_rope_cache import tiny


class RopeBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_baseline_bypasses_cache_and_temporary_method_restores_after_exception(self):
        net = tiny(); rope = net.feat_rope; original = rope._get_freqs
        with torch.no_grad(), cached_two_frame_rope(net) as info:
            cached = rope._get_freqs
            for method, hits in ((original, 0), (cached, 0), (original, 0), (cached, 1)):
                with bench.temporary_rope_method(rope, method):
                    actual = rope._get_freqs(2, 'cpu')
                    self.assertTrue(torch.equal(actual[0], original(2, 'cpu')[0]))
                self.assertIs(rope.__dict__['_get_freqs'], cached); self.assertEqual(info['cache_hits'], hits)
            with self.assertRaisesRegex(RuntimeError, 'intentional'):
                with bench.temporary_rope_method(rope, original): raise RuntimeError('intentional')
            self.assertIs(rope.__dict__['_get_freqs'], cached)
        self.assertNotIn('_get_freqs', rope.__dict__); self.assertTrue(info['restored'])
        self.assertEqual((info['cache_requests'],info['cache_hits'],info['cache_misses']),(2,1,1))

    def test_four_exact_preconditions_required_and_all_independent_repeats_checked(self):
        ids = ['a', 'b', 'c', 'd']; entries = bench.interleaved_schedule(ids)
        self.assertEqual(len(entries), 24); self.assertEqual(sum(e['arm'] == bench.ARMS[0] and e['order_in_pair'] == 0 for e in entries), 6)
        parity = [dict(sample_id=s, rgb_exact=True, latent_exact=True) for s in ids]
        bench.require_four_parities(parity, ids, rgb_required=True)
        for bad in (parity[:3], [{**p, 'rgb_exact': False} if i == 3 else p for i, p in enumerate(parity)]):
            with self.assertRaises(bench.BenchmarkFailure): bench.require_four_parities(bad, ids, rgb_required=True)
        raw = {i: (np.zeros((9, 1, 1, 3), np.uint8), np.zeros((1, 2, 3, 1, 1), np.float32)) for i in range(24)}
        rows = [{**e, 'raw': i} for i, e in enumerate(entries)]
        result = bench.repeat_report(rows, lambda r: raw[r['raw']]); self.assertTrue(result['all_pairs_exact'])
        self.assertEqual(len(result['pairs']), 12); self.assertEqual(len(result['repetitions']), 16)
        raw[23][0][1, 0, 0, 0] = 1
        result = bench.repeat_report(rows, lambda r: raw[r['raw']])
        self.assertFalse(result['all_pairs_exact']); self.assertFalse(result['all_repetitions_exact'])

    def test_pending_metadata_cannot_initialize_engine_or_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); manifest = root/'manifest.json'; manifest.write_text('{}')
            args = ['benchmark', '--reference', str(root/'ref'), '--data-run', str(root), '--out', str(root/'out'), '--metadata-only']
            with patch.object(sys, 'argv', args), patch.object(bench, 'inventory', return_value={'manifest_path': manifest}), \
                    patch.object(bench, 'newdev_ids', return_value=[]), \
                    patch.object(bench, 'read_reference', return_value={'ready_for_gpu': False, 'status': 'pending_reference', 'missing': ['audit.json']}), \
                    patch.object(bench, 'MotionEngine', side_effect=AssertionError('No model')):
                bench.main()
            self.assertFalse((root/'out').exists()); self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main(verbosity=2)
