"""Local regressions. Use real replay patches for motion. Synthetic data checks arithmetic only."""
import copy
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from . import half,linear,speed_review
from .verify import RUN,read
from .stages import checks

class Checks(unittest.TestCase):
    def test_linear_cpu_broadcast_and_restore_after_error(self):
        fc=torch.nn.Linear(3,2)
        model=SimpleNamespace(ctx=SimpleNamespace(engine=SimpleNamespace(dit=SimpleNamespace(
            blocks=[SimpleNamespace(ffn=[None,None,fc])]))))
        x=torch.arange(18.).reshape(2,3,3)
        y=fc(x)
        before=fc.forward
        with self.assertRaisesRegex(RuntimeError,'unwind'):
            with linear.optimize(model):
                self.assertTrue(torch.equal(fc(x),y))
                torch.testing.assert_close(linear.project(x,fc.weight,fc.bias,'broadcast'),y)
                raise RuntimeError('unwind')
        self.assertEqual(before,fc.forward)

    def test_real_gpu_artifacts(self):
        speed_review.audit()

    def test_reject_shifted_timestamp_or_frame(self):
        key='curve-07'
        e=read(half.OUT/(key+'.json'))['evidence']
        rec=read(half.IDS/(key+'.json'))
        current=np.load(half.WIDE/(key+'.npz'))
        fields=[current[k] for k in current.files if current[k].ndim==4 and current[k].dtype==np.uint8]
        frame=next(v[-1] for v in fields if half.digest(v[-1])==e['cutoff_sha'])
        shot=SimpleNamespace(driver=dict(key=key,cutoff_frame=e['cutoff']),history_times_s=rec['times'].copy(),
                             history_wide_rgb=[frame])
        half.load(shot)
        for variant in ('time','frame','pixel'):
            probe=copy.deepcopy(shot)
            if variant=='time':probe.history_times_s[-1]+=.05
            elif variant=='frame':probe.driver['cutoff_frame']+=1
            else:probe.history_wide_rgb[0][0,0,0]^=1
            with self.assertRaises(AssertionError):half.load(probe)

    def test_half_only_on_large_turns(self):
        idx=read(half.OUT/'index.json')
        original=read(RUN.parent/'v4-trace-20261214/adaptive/score47.json')
        wanted={w['key'] for w in original['windows'] if abs(w['request_deg'][-1])>half.LIMIT}
        self.assertEqual(wanted,set(idx['files']))
        self.assertEqual(len(wanted),7)
        for key in wanted:
            r=read(RUN/'arrival'/key/'result.json')
            receipt=r['trace']['shared']['retrieval']['tracking']['half']
            self.assertEqual(receipt['source_sha'],idx['files'][key])
            self.assertEqual(receipt['ids'],[r['cutoff']-1,r['cutoff']])

    def test_gate_not_rounded(self):
        s=read(RUN/'arrival/score7.json')
        r=s['groups']['large_right']
        self.assertFalse(checks(r,22)['end'])
        self.assertTrue(checks(r,22)['late'])
        self.assertFalse(checks(r,18)['continuity'])
        wrong=copy.deepcopy(r)
        wrong['end']['real']+=1
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):checks(wrong,22)

if __name__=='__main__':unittest.main()
