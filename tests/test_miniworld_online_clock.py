"""Causal history selection and display publication checks; no GPU/model load."""
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from run_miniworld_online import select_histories, ReplayBuffer, write_json, depth_preview


def observations():
    return [dict(frame_index=i, timestamp_s=100+i*.05,
                 speed_timestamp_s=100+i*.05-.02) for i in range(0, 42, 2)]


class OnlineClockTests(unittest.TestCase):
    def test_native_histories_end_at_one_cutoff(self):
        video, driver = select_histories(observations())
        self.assertEqual([r['frame_index'] for r in video],[34,36,38,40])
        self.assertEqual([r['frame_index'] for r in driver],[10,20,30,40])
        self.assertIs(video[-1],driver[-1])

    def test_missing_frames_are_not_padded(self):
        rows=observations()
        self.assertIsNone(select_histories(rows[:10]))
        self.assertIsNone(select_histories([r for r in rows if r['frame_index']!=20]))

    def test_future_can_rejected(self):
        rows=observations()
        rows[-1]['speed_timestamp_s']=rows[-1]['timestamp_s']+.001
        with self.assertRaisesRegex(ValueError,'CAN'):
            select_histories(rows)

    def test_timestamp_discontinuity_rejected(self):
        rows=observations()
        rows[-2]['timestamp_s']-=.2
        self.assertIsNone(select_histories(rows))

    def test_scene_generation_cannot_mix(self):
        rows=observations()
        for row in rows:row.update(epoch=1,route='one')
        rows[-1]['epoch']=2
        self.assertIsNone(select_histories(rows))
        rows[-1]['epoch']=1
        rows[-1]['route']='two'
        self.assertIsNone(select_histories(rows))

    def test_pause_and_switch_cannot_reuse_history(self):
        replay=ReplayBuffer('/tmp','day')
        replay.buffer.extend(observations())
        self.assertIsNotNone(replay.snapshot()[-1])
        replay.control('pause')
        self.assertIsNone(replay.snapshot()[-1])
        replay.control('select','night')
        epoch,clip,_,history=replay.snapshot()
        self.assertEqual((epoch,clip),(1,'night'))
        self.assertIsNone(history)

    def test_atomic_json_and_fixed_depth_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'status.json'
            write_json(p,{'sequence':1})
            write_json(p,{'sequence':2})
            self.assertIn('2',p.read_text())
            self.assertFalse(p.with_name('status.json.tmp').exists())
        rgb=depth_preview(np.array([[0.,np.inf,1.,80.]]))
        np.testing.assert_array_equal(rgb[0,:2],0)
        self.assertGreater(rgb[0,2,0],rgb[0,2,2])
        self.assertEqual(int(rgb[0,3,2]),255)


if __name__=='__main__':
    unittest.main()
