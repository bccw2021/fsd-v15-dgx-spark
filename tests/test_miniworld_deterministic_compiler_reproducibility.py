import copy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_miniworld_deterministic_compiler_reproducibility as audit


class Contracts(unittest.TestCase):
    def launch(self):
        run = audit.RUNS[0]
        return {'schema': 'miniworld-deterministic-compiler-launch-v1', 'status': 'complete',
            'environment': {'PYTHONHASHSEED': '17', 'TORCHINDUCTOR_DETERMINISTIC': '1',
                'TORCHINDUCTOR_CACHE_DIR': str(audit.BASE / 'deterministic-compiler-cache/inductor'),
                'TRITON_CACHE_DIR': str(audit.BASE / 'deterministic-compiler-cache/triton')},
            'inductor_deterministic': True, 'inductor_deterministic_after_entry': True,
            'cuda_initialized_before_entry': False, 'entry': audit.ENTRY,
            'output': str((audit.BASE / run).relative_to(audit.ROOT)),
            'command': f'/python {audit.WRAPPER} {Path(audit.ENTRY).name} --out {str((audit.BASE / run).relative_to(audit.ROOT))}',
            'created_utc': '2026-12-08T00:00:00+00:00', 'finished_utc': '2026-12-08T00:00:01+00:00'}

    def test_exact_rejects_bit_dtype_shape_and_fields(self):
        a = {'latents': np.zeros((1, 2), np.float32), 'prediction': np.zeros((1, 2), np.uint8)}
        self.assertTrue(audit.exact(a, copy.deepcopy(a)))
        for kind in ('bit', 'dtype', 'shape', 'field'):
            b = copy.deepcopy(a)
            if kind == 'bit': b['latents'][0, 0] = np.nextafter(np.float32(0), np.float32(1))
            if kind == 'dtype': b['latents'] = b['latents'].astype(np.float64)
            if kind == 'shape': b['latents'] = b['latents'].reshape(2, 1)
            if kind == 'field': del b['latents']
            self.assertFalse(audit.exact(a, b), kind)

    def test_launch_rejects_environment_and_actual_mode_drift(self):
        value = self.launch()
        audit.validate_launch(value, audit.RUNS[0])
        for field in value['environment']:
            bad = copy.deepcopy(value); bad['environment'][field] += '-changed'
            with self.assertRaises(AssertionError): audit.validate_launch(bad, audit.RUNS[0])
        for field in ('inductor_deterministic', 'inductor_deterministic_after_entry'):
            bad = copy.deepcopy(value); bad[field] = False
            with self.assertRaises(AssertionError): audit.validate_launch(bad, audit.RUNS[0])

    def test_launch_rejects_wrong_entry_output_or_incomplete(self):
        for field, replacement in (('status', 'running'), ('entry', 'test.py'),
                ('output', '../sealed-test'), ('command', '/python unrelated.py'),
                ('cuda_initialized_before_entry', True), ('finished_utc', '2025-01-01T00:00:00+00:00')):
            bad = self.launch(); bad[field] = replacement
            with self.assertRaises(AssertionError): audit.validate_launch(bad, audit.RUNS[0])


if __name__ == '__main__': unittest.main()
