"""CPU geometry checks with synthetic planes. No measured claims from synthetic data."""
import unittest
import numpy as np
import torch
from . import road


class TestRoad(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.k = np.array([[650., 0., 223.5], [0., 650., 127.5], [0., 0., 1.]])
        self.p = np.repeat(np.eye(4)[None], 9, axis=0)
        self.p[:, 2, 3] = np.linspace(0, 6, 9)
        self.p[:, 0, 3] = np.linspace(0, .35, 9)
        self.n = np.array([.008, .65, .025])
        y, x = np.mgrid[:256, :448]
        uv = np.stack([x, y], -1)
        rays = (uv - self.k[:2, 2]) / 650.
        inv = rays @ self.n[:2] + self.n[2]
        self.depth = torch.tensor(1. / np.maximum(inv, .001), dtype=torch.float32)
        self.loc = torch.tensor((uv + .5) / [224., 128.] - 1.,
                                dtype=torch.float32)[None].expand(8, -1, -1, -1)
        self.mask = torch.zeros(self.loc.shape[:-1], dtype=torch.bool)

    def run_case(self, mode='full', boxes=()):
        d = {}
        obs = {'objects': [{'box': b} for b in boxes]}
        xy, mask = road.correct(self.loc, self.mask, self.k, self.p,
                                self.depth, obs, d, mode)
        self.assertTrue(torch.isfinite(xy).all())
        self.assertTrue(torch.equal(self.loc[~mask], xy[~mask]))
        return xy, mask, d['road_plane']

    def test_plane_and_protected_car(self):
        self.depth[136:200, 200:260] = 4.
        self.depth[170:205, 100:115] = torch.nan
        xy, mask, info = self.run_case(boxes=[[200., 136., 259., 199.]])
        self.assertTrue(info['enabled'])
        np.testing.assert_allclose(info['normal_per_m'], self.n, atol=.0002)
        self.assertFalse(mask[:, 136:200, 200:260].any())
        self.assertTrue(mask[:, 170:190, 100:165].any())
        self.assertFalse(mask[:, :115].any())
        self.assertFalse(mask[:, 244:].any())
        self.assertGreater(mask.sum(), 0)

    def test_pitched_road_checked_by_ray_intersection(self):
        a = .052
        self.p[-1, :3, :3] = [[np.cos(a), 0., np.sin(a)], [0., 1., 0.],
                                [-np.sin(a), 0., np.cos(a)]]
        reference = self.p.copy()
        xy, mask, info = self.run_case()
        self.assertTrue(mask[-1, 180, 175])
        x, y = 175, 180
        ray = self.p[-1, :3, :3] @ np.linalg.solve(self.k, [x, y, 1.])
        t = self.p[-1, :3, 3].copy()
        t[1] = -np.dot(self.n, t) / self.n[1]
        expected = self.k @ (t + (1. - self.n @ t) * ray / (self.n @ ray))
        measured = (xy[-1, y, x].numpy() + 1) * [224., 128.] - .5
        np.testing.assert_allclose(measured, expected[:2]/expected[2], atol=.0001)
        np.testing.assert_array_equal(reference, self.p)
        weak, _, _ = self.run_case('mild')
        torch.testing.assert_close(weak, (xy + self.loc) * .5, atol=2e-7, rtol=1e-6)

    def test_occluded_source_and_invalid_depth(self):
        q, _, _ = self.run_case()
        source = (q[-1, 202, 170].numpy()+1) * [224., 128.] - .5
        x, y = np.rint(source).astype(int)
        self.depth[y-3:y+4, x-3:x+4] = 1.
        self.assertFalse(self.run_case()[1][-1, 202, 170])
        self.depth.fill_(torch.nan)
        self.assertFalse(self.run_case()[2]['enabled'])
        self.depth.fill_(5.)
        self.assertFalse(self.run_case()[2]['enabled'])

    def test_stopped_and_unknown_mode(self):
        self.p[:, :3, 3] = 0.
        xy, mask, info = self.run_case()
        self.assertFalse(info['enabled'])
        self.assertIs(xy, self.loc)
        self.assertIs(mask, self.mask)
        with self.assertRaises(ValueError):
            self.run_case('typo')


    def test_pavement_extends_near_field_and_respects_foreground(self):
        from . import pavement
        from types import SimpleNamespace
        shot=SimpleNamespace(K=self.k,poses_m=self.p,depth_m=self.depth)
        def apply(boxes):
            d={}
            result=pavement.correct(self.loc,self.mask,shot,{'objects':boxes},d,'pavement')
            return result[0],result[1]
        x,y=160,253
        xy,used=apply([])
        self.assertTrue(used[-1,y,x])
        self.assertFalse(used[:,0,0].any())
        u,v=(xy[-1,y,x].numpy()+1)*[224.,128.]-.5
        self.assertLess(v,y)
        _,protected=apply([{'box':[u-3,v-3,u+3,v+3]}])
        self.assertFalse(protected[-1,y,x])
        self.assertFalse(pavement.enabled(shot,{'applied':True,'mode':'pitch'}))
        self.assertTrue(pavement.enabled(shot,{'applied':True}))


if __name__ == '__main__':
    unittest.main()
