import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import diagnose_miniworld_residual_horizon as m

class Contracts(unittest.TestCase):
 def test_horizons_pair_before_average(self):
  rows={('a','x'):{'lpips_per_frame':list(range(8))},('a','c'):{'lpips_per_frame':[1]*8},('b','x'):{'lpips_per_frame':list(range(2,10))},('b','c'):{'lpips_per_frame':[2]*8}}
  with patch.object(m.np,'load',side_effect=AssertionError('Pixels forbidden')):r=m.aggregate(rows,['a','b'],'x','lpips','c')
  self.assertEqual(r['per_future_frame'],list(np.arange(8)-.5));self.assertEqual(r['first_four'],1.);self.assertEqual(r['last_four'],5.)
 def test_photometric_predecessor_uses_real_current(self):
  current=np.zeros((2,3,3),np.uint8);video=np.full((9,2,3,3),255,np.uint8);video[0]=128
  r=m.change(video,current)
  np.testing.assert_allclose(r['from_current_rms'],np.ones(8));np.testing.assert_allclose(r['successive_rms'],[1,0,0,0,0,0,0,0])
 def test_rank_and_constant_correlations(self):
  np.testing.assert_equal(m.rank([1,1,3]),[1.5,1.5,3]);self.assertIsNone(m.corr([2,2],[1,3])['pearson'])

if __name__=='__main__':unittest.main()
