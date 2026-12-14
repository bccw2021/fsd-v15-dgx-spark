"""CPU-only checks for frozen 20 Hz camera turn pairs."""
import unittest
import numpy as np

from .data import BIG, HISTORY, LAG, OUT, read, relative_yaw, requests, verify, yaw


class TurnPairs(unittest.TestCase):
    def test_rotation_sign_and_reference(self):
        # +/- 180 degree world-frame discontinuities must not flip relative yaw.
        angles=np.deg2rad(np.array([179.0]*16+[-153.0]))
        q=np.column_stack([np.cos(angles/2),np.zeros((17,2)),np.sin(angles/2)])
        self.assertAlmostEqual(yaw(q,np.array([0]))[0],28.)
        self.assertAlmostEqual(relative_yaw(q[0],-q[-1:])[0],28.)
        self.assertAlmostEqual(relative_yaw(q[-1],q[0:1])[0],-28.)

    def test_no_future_metadata_dependency(self):
        # Remove every label field before recomputing requests. The SHA still
        # identifies a frozen packet. The joint head never receives this hash.
        allow=('key','anchor','ids','times','route','day','folder','segment_index',
               'split','sha256','video_sha256')
        rows=[{k:r[k] for k in allow} for r in read(OUT/'index.json')]
        result=requests(rows,check=True)
        for r in rows:
            v=result[r['key']]
            self.assertEqual(v['ids'],(HISTORY+r['anchor']).tolist())
            self.assertEqual(v['ids'][-1],r['anchor'])

    def test_registered_packets(self):
        rows=read(OUT/'index.json')
        verify(rows,read(OUT/'requests.json'),check=True)
        self.assertEqual(sum(r['angle_deg']>=BIG for r in rows),12)
        self.assertEqual(sum(r['angle_deg']<=-BIG for r in rows),18)
        self.assertTrue(all(r['anchor']>=LAG for r in rows))


if __name__=='__main__':
    unittest.main()
