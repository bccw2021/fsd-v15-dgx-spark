"""CPU checks on the fixed vehicle-head training records only."""
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from V3.memory.motion import track
from . import track_head as head


def route_diagnostic():
    """Cross-fit only the available training routes. No model or threshold selection."""
    info = head.read(head.OUT/'summary.json')
    rows = head.read(head.OUT/'tracks.json')
    assert head.sha(head.OUT/'tracks.json') == info['tracks_sha256']
    assert head.sha(head.CKPT) == info['sha256']
    routes = sorted({r['route'] for r in rows})
    folds = []
    for heldout in routes:
        train = [{k:v for k, v in row.items() if k != 'score'} for row in rows if row['route'] != heldout]
        test = [r for r in rows if r['route'] == heldout]
        windows = [w for w in info['config']['windows'] if w['route'] != heldout]
        # Reuse the exact fit, throwing away fold checkpoints after scoring.
        with TemporaryDirectory(dir=head.OUT) as temp, redirect_stdout(StringIO()), \
                patch.object(head, 'training_data', return_value=(train, windows)), \
                patch.object(head, 'OUT', Path(temp)), patch.object(head, 'CKPT', Path(temp)/'track.pt'):
            head.fit()
            net = head.restore()
        baseline = np.mean([np.mean([r['target'] for r in train if r['route'] == route])
                            for route in routes if route != heldout])
        y = np.array([r['target'] for r in test])
        score = np.array([head.score(net, r['box'], r['motion'], r['speed_mps'], r['dt']) for r in test])
        folds.append(dict(route=heldout, train=len(train), test=len(test), windows=sorted({r['key'] for r in test}),
                          mse=float(np.mean((score-y)**2)), constant_mse=float(np.mean((baseline-y)**2))))
    assert sum(r['test'] for r in folds) == len(rows)
    assert head.sha(head.CKPT) == info['sha256']
    result = dict(method='Leave one complete training route out. Each route has equal weight. '
                         'Constant predictor is the remaining training routes’ mean target. No replay data.',
                  command='CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=17 '
                          'python3 -B -c "from V3.visibility.track_head_test import route_diagnostic; route_diagnostic()"',
                  tracks_sha256=info['tracks_sha256'], config_sha256=head.sha(head.OUT/'summary.json'),
                  code_sha256=head.sha(__file__), diagnostic_only=True, folds=folds,
                  improved=sum(r['mse'] < r['constant_mse'] for r in folds),
                  **{k:float(np.mean([f[k] for f in folds])) for k in ('mse', 'constant_mse')})
    head.save(head.OUT/'route_check.json', result)
    print(result['mse'], result['constant_mse'], result['improved'], len(folds))


class VehicleHeadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.net = head.restore()
        cls.rows = head.read(head.OUT/'tracks.json')
        cls.info = head.read(head.OUT/'summary.json')

    def test_checkpoint(self):
        saved = torch.load(head.CKPT, weights_only=True, map_location='cpu')
        self.assertEqual(saved['config'], self.info['config'])
        self.assertEqual(saved['history'], head.read(head.OUT/'steps.json'))
        self.assertEqual(len(saved['history']), saved['epoch'])
        self.assertEqual(saved['step'], head.EPOCHS)
        self.assertTrue(saved['optimizer']['state'])
        self.assertTrue(all(int(s['step']) == head.EPOCHS for s in saved['optimizer']['state'].values()))
        self.assertFalse(self.net.training)
        self.assertTrue(all(not p.requires_grad and p.device.type == 'cpu' for p in self.net.parameters()))
        before = torch.get_rng_state()
        head.restore()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_inference_and_reflection(self):
        # Once loaded there are no file or label reads.
        with patch.object(head, 'read', side_effect=AssertionError), patch.object(np, 'load', side_effect=AssertionError):
            for tr in self.rows:
                box, m = tr['box'], tr['motion']
                args = tr['speed_mps'], tr['dt']
                val = head.score(self.net, box, m, *args)
                self.assertAlmostEqual(val, tr['score'], places=6)
                self.assertTrue(0 <= val <= 1)
                l, t, r, b, c = box
                mx, my = m['fb_error']
                flip = dict(m, dx=-m['dx'], deg_s=-m['deg_s'], fb_error=[-mx, my])
                self.assertEqual(val, head.score(self.net, [832-r, t, 832-l, b, c], flip, *args))

    def test_missing_and_invalid_observations(self):
        tr = self.rows[0]
        box, m, v, dt = tr['box'], tr['motion'], tr['speed_mps'], tr['dt']
        self.assertEqual(head.score(self.net, box, None, v, dt), 0.)
        for motion, speed, gap in [(m, v, .25), (m, -1., dt), (m, float('nan'), dt),
                                   (dict(m, fb_error=[3, 0]), v, dt), (dict(m, cost=.2), v, dt)]:
            with self.assertRaises(ValueError):
                head.score(self.net, box, motion, speed, gap)

    def test_match_agrees_with_original_tracker(self):
        active = 0
        for window in self.info['config']['windows']:
            key = window['key']
            subset = [tr for tr in self.rows if tr['key'] == key]
            if not subset:
                continue
            with np.load(head.TRAIN/'data'/(key+'.npz')) as p:
                wide = torch.from_numpy(p['wide']).permute(0, 3, 1, 2).float()/127.5-1
                k = p['K']
            for tr in subset:
                motion = track(wide, tr['box'], k[0, 0], k[0, 2]+192, window['bg_deg'], tr['dt'])
                if abs(tr['motion']['deg_s']) >= 2.5:
                    self.assertEqual(motion, tr['motion'])
                    active += 1
                else:
                    self.assertIsNone(motion)
        self.assertEqual(active, self.info['counts']['moving'])

    def test_reproduce_training_evidence(self):
        self.assertTrue(self.info['train_only'])
        self.assertEqual(head.sha(head.OUT/'tracks.json'), self.info['tracks_sha256'])
        for path, digest in self.info['config']['hashes'].items():
            self.assertEqual(head.sha(head.ROOT/path), digest)
        items, windows = head.training_data()
        self.assertEqual(windows, self.info['config']['windows'])
        self.assertEqual(len(windows), 32)
        self.assertEqual(len(items), self.info['counts']['tracks'])
        for tr, saved in zip(items, self.rows, strict=True):
            self.assertEqual(tr, {k:v for k, v in saved.items() if k != 'score'})
            self.assertEqual(len(tr['visible']), len(tr['position']))
            self.assertLessEqual(len(tr['velocity']), max(0, len(tr['contour'])-1))
            self.assertTrue(0 <= tr['target'] <= 1)
        for key in ('position', 'contour', 'velocity'):
            self.assertEqual(sum(len(tr[key]) for tr in items), self.info['counts'][key])


if __name__ == '__main__':
    unittest.main()
