import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
import numpy as np
from .refit import native_log
from .adapter import RegionRank
from .train import snapshot

class Portability(unittest.TestCase):
    def test_safe_load(self):
        rank=RegionRank()
        opt=torch.optim.AdamW(rank.parameters())
        history=native_log([dict(cutoff=np.float64(12.5))])
        self.assertIs(type(history[0]['cutoff']),float)
        with TemporaryDirectory() as name:
            p=Path(name)/'state.pt'
            snapshot(p,rank,opt,{'contract':'test'},1,history)
            after=torch.load(p,weights_only=True,map_location='cpu')
            self.assertEqual(history,after['history'])
            for n,v in rank.state_dict().items():self.assertTrue(torch.equal(v,after['model'][n]))
