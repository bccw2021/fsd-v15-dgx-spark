"""Synthetic readiness identities; no actual test payloads are opened."""
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'tests')]
from evaluate_miniworld_sealed_test import cohort_from_readiness
from test_miniworld_sealed_test_contract import fixture


class CohortTests(unittest.TestCase):
    def readiness(self):
        _,samples=fixture()
        return {'samples':[{**s,'eval_partition':s['partition']} for s in samples]}

    def test_copy_real_partition_identity_and_exclude_nonidentity_fields(self):
        ready=self.readiness()
        for row in ready['samples']:row['future_xy_m']=object()
        rows=cohort_from_readiness(ready)
        self.assertEqual(len(rows),64)
        self.assertTrue(all(r['partition']=='test' for r in rows))
        self.assertTrue(all(set(r)=={'sample_id','route','recording_day','split','partition'} for r in rows))

    def test_wrong_partition_never_relabelled_and_duplicates_rejected(self):
        ready=self.readiness();ready['samples'][0]['eval_partition']='dev'
        with self.assertRaisesRegex(ValueError,'relabeling'):cohort_from_readiness(ready)
        ready=self.readiness();ready['samples'][0]=ready['samples'][1].copy()
        with self.assertRaises(ValueError):cohort_from_readiness(ready)


if __name__=='__main__':unittest.main(verbosity=2)
