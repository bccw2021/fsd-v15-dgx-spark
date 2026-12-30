"""CPU contract tests. Actual GPU numeric equivalence is checked by probe.py."""
from pathlib import Path
from types import SimpleNamespace as Record
from unittest.mock import patch
import os
import subprocess
import sys
import unittest

import torch
from V3 import continuity
from V4.stream import wan
from . import speed, compact


def _pack_reference():
    """Called in a fresh process with the CPU Triton interpreter selected."""
    if os.environ.get('TRITON_INTERPRET') != '1':
        raise RuntimeError('CPU interpretation required')
    stream = torch.Generator().manual_seed(17)
    for t in (1,2,4):
        for p in (1,2):
            x = torch.randn(1,3,t,13,61,dtype=torch.bfloat16,generator=stream)
            # Retain only the trailing frames. The channel stride is intentionally
            # larger than the size of the active history.
            h = torch.randn(1,3,4,13,61,dtype=torch.bfloat16,generator=stream)[:,:,-p:]
            expected = torch.nn.functional.pad(torch.cat((h,x),dim=2),(1,1,1,1,2-p,0))
            actual = compact._pack(x,h)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0,check_stride=True)


class TestSpeed(unittest.TestCase):
    def test_border_pack(self):
        env = dict(os.environ,TRITON_INTERPRET='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B','-c',
            'from V4.parallax.test_speed import _pack_reference; _pack_reference()'],
            cwd=Path(__file__).resolve().parents[2], env=env, check=True,timeout=60)

    def test_constant_scope(self):
        calls = []
        def measure(x):
            calls.append(x)
            return x + 1
        d = dict(reused_context=0)
        for value in (7,12):
            fn = speed._constant(measure,d)
            self.assertEqual(fn(value),value+1)
            self.assertEqual(fn(value),value+1)
        self.assertEqual(calls,[7,12])
        self.assertEqual(d['reused_context'],2)

    def test_paired_halves_and_exception(self):
        target = torch.arange(1344,dtype=torch.float32)[None,:,None]
        src = torch.cat([target,target],1)
        freqs = torch.cat([target[0],target[0]],0)
        def matrix(phase,freqs,heads):
            return phase + freqs
        mock = Record(matrices=matrix,rotate=object())
        old_norm,old_conv = wan._norm,wan._conv
        identity = lambda: torch.nn.Identity()
        ca = Record(norm_q=identity(),norm_k=identity(),norm_k_img=identity())
        sa = Record(norm_q=identity(),norm_k=identity())
        block = Record(self_attn=sa,cross_attn=ca)
        model = Record(ctx=Record(engine=Record(dit=Record(blocks=[block]))))
        d = {}
        with patch.object(continuity,'rotary',mock,create=True):
            with self.assertRaisesRegex(RuntimeError,'probe failure'):
                with compact.apply(model,'compact',d):
                    output = mock.matrices(src,freqs,12)
                    self.assertTrue(torch.equal(torch.cat([output,output],1),matrix(src,freqs,12)))
                    self.assertIsNot(wan._norm,old_norm)
                    self.assertIsNot(wan._conv,old_conv)
                    with self.assertRaises(ValueError):
                        mock.matrices(target,freqs,12)
                    ca.norm_k(target)
                    ca.norm_k(target)
                    self.assertEqual(d['reused_context'],1)
                    self.assertIs(sa.norm_q(src),src)  # CPU fallback
                    raise RuntimeError('probe failure')
        self.assertIs(wan._norm,old_norm)
        self.assertIs(wan._conv,old_conv)
        self.assertIs(mock.matrices,matrix)
        self.assertIs(ca.norm_k(src),src)
        self.assertEqual(d['half_phase'],1)

    def test_base_and_invalid(self):
        with speed.apply(None,'base',{}) as value:
            self.assertIsNone(value)
        with self.assertRaises(ValueError):
            with speed.apply(None,'approx',{}):
                self.fail('unexpected mode')


if __name__=='__main__':
    unittest.main()
