"""Contract tests. Synthetic patterns check algorithms, never model performance."""
import unittest

import numpy as np
from . import geometry as g


class GeometryTest(unittest.TestCase):
    def test_margin_and_cutoff_crop(self):
        original=g.regions([[202,125,242,139,0.8]],192)
        centred=g.regions([[10,125,50,139]])
        for key in g.REGIONS:
            np.testing.assert_array_equal(original[key],centred[key])
        self.assertFalse(centred['road'][130,40])
        margin=g.regions([[198,125,221,137]])
        self.assertFalse(margin['road'][139,230])
        self.assertTrue(margin['road'][139,232])
        self.assertFalse((g.BG&g.ROAD).any())
        for out in ([0,22,28,88],[802,40,819,110]):
            np.testing.assert_array_equal(g.regions([out],192)['background'],g.BG)

    def test_empty_missing_and_unrelated_edges(self):
        support=np.ones((41,45),bool)
        ref=np.zeros(support.shape,bool)
        ref[15:25,20]=True
        zero=np.zeros(support.shape,np.uint8)
        def result(a,b,theta=zero):
            counts=g.edge_counts((a,zero),(b,theta),support)
            counts.update(g.motion_counts([],[],[]))
            return g.metrics(counts)
        self.assertEqual(result(ref,ref)['edge_f1'],1.)
        missing=result(ref,ref&False)
        self.assertEqual(missing['edge_f1'],0.)
        self.assertEqual(missing['edge_mae_px'],12.)
        self.assertIsNone(missing['edge_precision'])
        self.assertIsNone(result(ref&False,ref)['edge_f1'])
        self.assertEqual(result(ref,ref,zero+3)['edge_f1'],0.)
        self.assertEqual(result(ref,ref,zero+5)['edge_f1'],1.)
        self.assertEqual(result(ref,np.roll(ref,3,axis=1))['edge_f1'],1.)
        shifted=result(ref,np.roll(ref,4,axis=1))
        self.assertEqual(shifted['edge_f1'],0.)
        self.assertEqual(shifted['edge_mae_px'],4.)

    def test_missing_points_and_drift(self):
        pairs=[(40,40,45,40)]*4
        row=g.motion_counts(pairs,[None,[0,0,0,0],[5,0,5,0],[-2,0,2,0]],[1,3])
        counts=dict(edges_real=0,edges_pred=0,edges_found=0,edges_explained=0,edge_distance_sum_px=0)
        summary=g.metrics({**row,**counts})
        self.assertEqual(summary['motion_success'],.25)
        self.assertEqual(summary['motion_coverage'],.75)
        self.assertEqual(summary['common_motion_mae_px'],2.)
        self.assertEqual(summary['observed_motion_px'],5.)

    def test_roundtrip_and_frame_pairing(self):
        texture=np.random.default_rng(17).integers(0,256,(256,448),np.uint8)
        gt=[texture,np.roll(texture,2,axis=1)]
        bad=[texture,np.zeros_like(texture)]
        score=g.evaluate_frame(gt,dict(draft=gt,wan=bad,rgb=gt),1,[g.regions([])]*2)
        for roi in g.REGIONS:
            ref=score['draft'][roi]
            self.assertGreater(ref['references'],0)
            self.assertEqual(ref['motion_success'],1.)
            self.assertEqual(ref['edge_f1'],1.)
            self.assertEqual(score['wan'][roi]['motion_success'],0.)
            self.assertEqual(score['rgb'][roi]['common'],0)


if __name__=='__main__':
    unittest.main()
