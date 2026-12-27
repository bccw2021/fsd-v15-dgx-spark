"""Check the causal gate from stored artifacts with NumPy, without a GPU."""
from pathlib import Path
import json
import unittest
import numpy as np

RUN=Path(__file__).resolve().parents[2]/'runs/v3-reentry-20261214'

def load(path):
    return json.loads(path.read_text())

class AnchorContract(unittest.TestCase):
    def test_only_decode_input_changes(self):
        active=load(RUN/'anchor/partial.json')['keys']
        self.assertEqual(len(active),7)
        fired=0
        for key in active:
            joint=RUN/'joint'/key
            x=load(joint/'result.json')
            for arm,strength in [('ground',.35), ('anchor',.65)]:
                folder=RUN/arm/key
                y=load(folder/'result.json')
                for field in ['input_sha256','wide_sha256','draft_sha256','history','tuning']:
                    self.assertEqual(x[field],y[field])
                for field in ['source_sha256','prior_latent_sha','condition_rgb_sha','camera_hashes',
                              'source_c2w_m','target_c2w_m','method','noise_sha256']:
                    self.assertEqual(x['trace'][field],y['trace'][field])
                info=y['trace']['shared']
                arrivals=info['retrieval'].get('arrivals')
                if not arrivals:
                    self.assertNotIn('ground',info)
                    self.assertEqual(y['rgb_sha256'],x['rgb_sha256'])
                    continue
                for item in arrivals:
                    self.assertEqual(item['past_frames'],y['history'][-2:])
                    self.assertLessEqual(max(map(abs,item['match']['fb'])),1)
                    self.assertGreaterEqual(item['match']['score'],.88)
                fired+=1
                self.assertEqual(info['ground']['strength'],strength)
                with np.load(folder/'masks.npz') as masks:
                    miss=masks['void'].reshape(2,4,32,8,56,8).mean((1,3,5))[:,None]
                area=np.load(folder/'object_weight.npy')
                old=np.load(joint/'alpha.npy')
                new=np.load(folder/'alpha.npy')
                weight=(1-np.clip(area,0.,1.))**2*(1-miss)**2
                expected=old+strength*weight*np.maximum(.97-old,0)
                np.testing.assert_allclose(expected,new,rtol=0.,atol=2e-7)
                np.testing.assert_array_equal(old[miss==1],new[miss==1])
                self.assertTrue(np.all(new>=old))
                self.assertLessEqual(new.max(),.970001)
        self.assertEqual(fired,2)

    def test_previews_never_pass(self):
        for name in ['anchor','extent','ground','joint']:
            v=load(RUN/name/'diagnostic.json')
            self.assertTrue(v['partial'])
            self.assertIsNone(v['passes'])
            self.assertEqual(len(v['checks']),27)
        full=load(RUN/'anchor/verdict.json')
        self.assertTrue(full['passes'])
        self.assertEqual(len(full['checks']),27)
        self.assertTrue(all(full['checks'].values()))
        self.assertEqual(full['unchanged'],40)
        self.assertEqual(full['vs_daylight']['lost'],[])
        self.assertEqual(len(full['partial_review']['observations']),6)
        trace=load(RUN/'anchor/trace.json')
        self.assertEqual(len(trace),47)
        self.assertEqual([k for k in trace if not trace[k]['same_rgb']],['curve-05'])

if __name__=='__main__':unittest.main()
