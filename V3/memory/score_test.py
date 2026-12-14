"""Identity and time tests using the actual long-arm replay. No writes to the archive."""
import unittest
from copy import deepcopy
import numpy as np
from . import score as s


class Attribution(unittest.TestCase):
    def test_disallow_late_and_repeated_observations(self):
        key="curve-01"
        root=s.RUN/"long"/key
        path=s.RUN/"history"/(key+".npz")
        bank=s.read(root/"result.json")["trace"]["shared"]["retrieval"]["bank"]
        anchor=s.read(root/"driver.json")["cutoff_frame"]
        s.verify_history(path,bank,anchor)
        for k in ("ids","times","speed_times"):
            changed=deepcopy(bank)
            changed[k][-1]=changed[k][-2]
            with self.assertRaises(ValueError):
                s.verify_history(path,changed,anchor)

    def test_attribution_frames(self):
        for key in ("curve-01","curve-04"):
            path=s.RUN/"long"/key
            row=dict(key=key,cutoff=s.read(path/"driver.json")["cutoff_frame"])
            s.check_sources(s.RUN/"long","long",row)
            current=s.turn.masks(path,"long")
            base=s.turn.masks(s.BASE/"sensor"/key,"sensor")
            delta=base["void"] & ~current["void"]
            self.assertEqual(delta.sum((1,2)).tolist(),row["bank"]["frame_hits"])
            self.assertEqual(int(delta.sum()),sum(row["bank"]["by_lag"].values()))
            self.assertEqual(int(base["void"].sum()),row["bank"]["queries"])
            self.assertTrue(np.array_equal(current["outside"],base["outside"]))

    def test_sealed_controls(self):
        prev=s.read(s.old.PRIOR/"scores.json")
        controls,_=s.controls("long",prev,set(prev["keys"]))
        self.assertEqual(set(controls),{"sensor","aligned"})
        self.assertEqual(len(controls["sensor"][1]),47)


if __name__=="__main__":
    unittest.main()
