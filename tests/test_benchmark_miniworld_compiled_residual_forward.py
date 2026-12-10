import copy
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
import benchmark_miniworld_compiled_residual_forward as b


class BenchmarkContractTests(unittest.TestCase):
    def test_complete_balanced_interleaving_and_budget(self):
        ids=['a','b','c','d'];rows=b.schedule(ids)
        self.assertEqual(len(rows),24)
        for arm in b.ARMS:
            self.assertEqual(sum(r['arm']==arm for r in rows),12)
            self.assertEqual(sum(r['arm']==arm and r['order_in_pair']==0 for r in rows),6)
        for invalid in (ids[:3],['a','a','c','d']):
            with self.assertRaises(ValueError):b.schedule(invalid)

    def test_latent_differences_do_not_claim_quality_equivalence(self):
        expected=np.zeros((1,2,3,2,2),np.float32);actual=expected.copy()
        self.assertTrue(b.latent_difference(actual,expected)['latent_exact'])
        actual[:,:,2]=.125
        result=b.latent_difference(actual,expected)
        self.assertFalse(result['latent_exact']);self.assertEqual(result['latent_max_abs_per_frame'],[0.,0.,.125])
        actual[0,0,0,0,0]=np.nan
        with self.assertRaises(ValueError):b.latent_difference(actual,expected)

    def test_summary_requires_all_original_order_and_finite_wall(self):
        ids=['a','b','c','d'];rows=[{**r,'model_wall_seconds':.2 if r['arm']=='eager' else .1} for r in b.schedule(ids)]
        result=b.summarize(rows,ids)
        self.assertAlmostEqual(result['paired_compiled_minus_eager_s']['median'],-.1)
        for kind in ('missing','reordered','nonfinite'):
            bad=copy.deepcopy(rows)
            if kind=='missing':bad.pop()
            elif kind=='reordered':bad[0],bad[1]=bad[1],bad[0]
            else:bad[0]['model_wall_seconds']=float('nan')
            with self.assertRaises(ValueError):b.summarize(bad,ids)

    def test_binding_restored_after_error(self):
        old=b.residual.forward_causal_prefix
        replacement=lambda *args:None
        with self.assertRaises(RuntimeError):
            with b.forward_binding(replacement):
                self.assertIs(b.residual.forward_causal_prefix,replacement)
                raise RuntimeError('fixture')
        self.assertIs(b.residual.forward_causal_prefix,old)


if __name__=='__main__':unittest.main()
