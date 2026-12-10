"""CPU-only checks. Generated test patterns never enter the evaluation summaries."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quality as q
from make_video import comparison, encode, probe, LABELS


class TestQuality(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 96, 160
        self.xy = q.xy_grid(self.h, self.w)
        self.K = np.array([[125, 0, 79.5], [0, 125, 47.5], [0, 0, 1.]])
        self.rng = np.random.default_rng(723)
        self.im = self.rng.integers(0, 256, (self.h,self.w,3), np.uint8)
        self.poses = np.tile(np.eye(4), (61,1,1))

    def test_geometry_and_mask(self):
        def region(yaw):
            c,s = np.cos(yaw), np.sin(yaw)
            pose = np.eye(4)
            pose[:3,:3] = [[c,0,s],[0,1,0],[-s,0,c]]
            return q.new_region(self.xy, self.K, np.eye(4), pose)
        self.assertFalse(region(0).any())
        l,r = region(-.22), region(.22)
        self.assertTrue(np.array_equal(l[:,::-1], r))
        self.assertTrue(l[:,0].all() and r[:,-1].all())
        self.assertFalse(l[self.h//2,-1] or r[self.h//2,0])
        x = np.arange(self.w)
        angles = np.arctan((x-self.K[0,2])/self.K[0,0])
        self.assertTrue(np.array_equal(r[self.h//2], angles+.22 > np.arctan(80/125)))

    def test_both_flows_and_cutoff(self):
        delta = np.zeros_like(self.xy)
        delta[...,0] = 4
        im2 = np.roll(self.im, 4, axis=1)
        region = self.xy[...,0] < 4
        r, keep, _ = q.flow_stats(self.im, im2, self.xy, delta, -delta, region)
        self.assertEqual(r["warp_mae"], 0.)
        self.assertEqual(r["fold_rate"], 0.)
        self.assertEqual(r["dx_px"], 4.)
        self.assertTrue(np.array_equal(keep, ~region))
        self.assertIsNone(r["new_warp_mae"])
        self.assertEqual(r["new_coverage"],0)
        bad = q.flow_stats(self.im, im2, self.xy, delta*0, -delta, region)[0]
        self.assertEqual(bad["coverage"],0)
        self.assertIsNone(bad["warp_mae"])

    def test_periodic_and_motion(self):
        gray = q.cv2.cvtColor(self.im,q.cv2.COLOR_RGB2GRAY)
        pattern = np.uint8((self.xy[...,0] % 8 == 0) & (self.xy[...,1]%8 == 0))*255
        self.assertGreater(q.grid_score(pattern), q.grid_score(gray) + 15)
        self.assertEqual(q.grid_score(gray*0), 0.)
        self.assertIsNone(q.grid_score(gray, pattern > 0))
        r = q.corner_geometry(gray, np.roll(gray, 3, axis=1),self.K,np.eye(4),np.eye(4))
        self.assertGreaterEqual(r["lk_points"], 12)
        self.assertLess(r["lk_yaw_deg"], -0.5)
        self.assertAlmostEqual(r["lk_rotation_px"], 3, delta=.1)
        self.assertLess(r["lk_nonrigid_px"], .1)
        blank = q.corner_geometry(gray*0, gray*0, self.K, np.eye(4), np.eye(4))
        self.assertIsNone(blank["lk_rotation_px"])

    def test_equal_pixels_and_tamper(self):
        rgb = np.stack([np.roll(self.im,i,axis=1) for i in range(61)])
        d, base = q.measure(rgb, self.poses, self.K, store=True)
        self.assertEqual(len(d["rows"]),60)
        self.assertIsNone(d["summary"]["new_warp_mae"])
        self.assertIsNone(d["summary"]["lk_same_direction"])
        self.assertGreater(d["summary"]["motion_px"], .5)
        self.assertEqual(d["valid"]["warp_mae"],60)
        for keep,err in base:
            keep[:, self.w//2:] = False
            err[:] = 25
            err[:, self.w//2:] = 0
        output,_ = q.measure(rgb,self.poses,self.K,base)
        self.assertAlmostEqual(output["summary"]["baseline_common_warp_mae"],25)
        self.assertLessEqual(output["summary"]["common_coverage"],.5)
        with self.assertRaises(ValueError):
            q.validate(rgb[1:],self.poses,self.K)
        with self.assertRaises(ValueError):
            q.validate(rgb,self.poses*0,self.K)
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ["original", "all"]:
                sub = Path(tmp)/arm
                sub.mkdir()
                np.save(sub/"rgb.npy",rgb)
                np.save(sub/"poses.npy", self.poses)
                np.save(sub/"K.npy",self.K if arm=="original" else self.K+np.diag([1.,0,0]))
            with self.assertRaisesRegex(ValueError, "Unmatched pose"):
                q.one_case((Path(tmp),["original","all"],None))

    def test_video(self):
        rgb = np.stack([np.roll(self.im,i,axis=1) for i in range(61)])
        frames = {name:np.uint8(rgb+n) for n,name in enumerate(LABELS)}
        mosaic = comparison(frames, "day-pan_left", 10)
        for k,name in enumerate(["start", *LABELS]):
            x,y = 10+(k%3)*(10+self.w), 56+(k//3)*(38+self.h+10)+38
            expected = frames[name] if k else np.broadcast_to(rgb[0],rgb.shape)
            self.assertTrue(np.array_equal(mosaic[:,y:y+self.h,x:x+self.w], expected))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"views.mp4"
            self.assertEqual(encode(path,mosaic),probe(path))
            with self.assertRaises(ValueError):
                encode(path,rgb[:60])
            self.assertEqual(probe(path)["nb_read_frames"],"61")


if __name__ == "__main__":
    unittest.main()
