"""Regression and failure checks on the real four-frame observation packets."""
import copy
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import associate as ids


def shot(key):
    with np.load(ids.WIDE / f'{key}.npz', allow_pickle=False) as data:
        frames = data['ids'].tolist()
        driver = dict(key=key, history_ids=frames, cutoff_frame=frames[-1])
        return SimpleNamespace(driver=driver, history_times_s=data['times'], history_wide_rgb=data['rgb'])


def recorded(key):
    return json.loads(ids.path_for(key).read_text())


def rerun(packet, detections):
    key = packet.driver['key']
    cutoff = json.loads((ids.CUTOFF / f'cutoff-{key}.json').read_text())
    return ids.associate(ids.host_cv(), key, packet.history_wide_rgb, packet.driver['history_ids'],
                         packet.history_times_s, cutoff, detections)


class AssociationTest(unittest.TestCase):
    def test_load_without_host_libraries(self):
        packet = shot('curve-01')
        with patch.dict(sys.modules, {'cv2': None, 'onnxruntime': None}):
            self.assertEqual(ids.load(packet), recorded('curve-01'))
        packet.history_wide_rgb[[0, 1]] = packet.history_wide_rgb[[1, 0]]
        with self.assertRaisesRegex(ValueError, 'History mismatch'):
            ids.load(packet)

    def test_missing_or_mixed_history(self):
        for change in ('timestamp', 'id', 'missing', 'cutoff', 'foreign', 'large_gap'):
            with self.subTest(change=change), self.assertRaises(ValueError):
                packet = shot('curve-05')
                if change == 'timestamp':
                    packet.history_times_s[0] += .001
                if change == 'large_gap':
                    packet.history_times_s[0] -= .5
                if change == 'id':
                    packet.driver['history_ids'][0] -= 2
                if change == 'missing':
                    packet.history_wide_rgb = packet.history_wide_rgb[1:]
                if change == 'cutoff':
                    packet.driver['cutoff_frame'] += 2
                if change == 'foreign':
                    packet.driver['key'] = 'curve-06'
                ids.load(packet)

    def test_packed_input_and_cross_tile_rejection(self):
        packet = shot('curve-01')
        images = packet.history_wide_rgb
        original = recorded('curve-01')['detections'][1][0]

        def detector(sheet):
            self.assertEqual(sheet.shape, (832, 832, 3))
            for i, top in enumerate(ids.TILE_Y):
                np.testing.assert_array_equal(sheet[top:top+256], images[i])
            x, y, r, b, score = original['box']
            top = ids.TILE_Y[1]
            return [dict(xyxy=[x, y+top, r, b+top], score=score, label=original['label']),
                    dict(xyxy=[x, y+top, r, b+ids.TILE_Y[2]], score=score, label=original['label'])]

        self.assertEqual(ids.detect_history(detector, images[:-1]), [[], [original], []])
        with self.assertRaises(ValueError):
            ids.detect_history(detector, images)

    def test_truncation_and_no_speculative_extension(self):
        record = recorded('curve-01')
        tracks, rejected = rerun(shot(record['key']), record['detections'])
        self.assertEqual((tracks, rejected), (record['tracks'], record['rejected']))
        edge = next(t for t in tracks if t['box'][2] == 832)
        self.assertTrue(edge['trusted'])
        self.assertEqual([(o['frame'], o['dx'], o['dy'], o['source']) for o in edge['history']],
                         [(388, 32, -5, 'detector')])
        self.assertAlmostEqual(edge['vx'], -32 / (record['times'][-1]-record['times'][-2]))
        entering = recorded('curve-05')['tracks'][2]
        self.assertEqual(entering['history'], [])
        self.assertFalse(entering['trusted'])
        self.assertIsNone(entering['vx'])
        self.assertEqual(recorded('curve-09')['tracks'], [])

    def test_missed_detection_and_recovery(self):
        record = recorded('curve-05')
        packet = shot(record['key'])
        # Withhold one strong and one weaker detection from the same real image.
        detections = record['detections']
        dropped = {record['tracks'][i]['history'][1]['det_index'] for i in (0, 3)}
        detections[1] = [d for i, d in enumerate(detections[1]) if i not in dropped]
        tracks, _ = rerun(packet, detections)
        self.assertEqual([o['source'] for o in tracks[3]['history']], ['detector', 'patch', 'detector'])
        self.assertIsNone(tracks[3]['history'][1]['box'][4])
        self.assertTrue(tracks[3]['trusted'])
        self.assertEqual([(o['lag'], o['gap']) for o in tracks[0]['history']], [(1, 0), (3, 1)])
        empty, _ = rerun(packet, [[], [], []])
        self.assertFalse(any(t['trusted'] for t in empty))
        # Actual one-frame gap. Never invent the missing box or decrement time by one.
        key = 'x02349b157c70d92e-001'
        tracks, _ = rerun(shot(key), recorded(key)['detections'])
        self.assertEqual([(o['lag'], o['gap']) for o in tracks[1]['history']], [(1, 0), (3, 1)])
        self.assertTrue(tracks[1]['trusted'])

    def test_overlap_and_duplicate_rejection(self):
        key = 'x02349b157c70d92e-006'
        record = recorded(key)
        tracks, events = rerun(shot(key), record['detections'])
        self.assertIn(dict(frame=934, id=tracks[4]['id'], reason='competing assignments'), events)
        self.assertNotIn(934, [o['frame'] for o in tracks[4]['history']])
        # Two identical proposals cannot consume a single past observation twice.
        obs = tracks[0]['history'][0]
        twins = [dict(id=str(i), history=[]) for i in range(2)]
        events = ids.assign(twins, [obs, copy.deepcopy(obs)], record['detections'][2], obs['frame'])
        self.assertEqual([e['reason'] for e in events], ['overlapping projections']*2)
        self.assertFalse(any(t['history'] for t in twins))

    def test_every_window_is_bound_and_one_to_one(self):
        records = [r for r in json.loads((ids.WIDE/'index.json').read_text()) if r['split']=='replay']
        self.assertEqual((len(records), len({r['route'] for r in records})), (47, 24))
        seen_ids = set()
        trusted = 0
        for item in records:
            record = ids.load(shot(item['key']))
            self.assertEqual(record['packet_sha256'], item['sha256'])
            self.assertEqual(record['frame_ids'], item['ids'])
            self.assertEqual(record['times'], item['times'])
            self.assertEqual(sum(record['timing'].values()), record['seconds'])
            self.assertTrue(all(t >= 0 for t in record['timing'].values()))
            cutoff = ids.CUTOFF / ('cutoff-' + item['key'] + '.json')
            self.assertEqual(record['cutoff_sha256'], ids.sha(cutoff))
            self.assertEqual([t['box'] for t in record['tracks']], json.loads(cutoff.read_text())['boxes'])
            used = set()
            for track in record['tracks']:
                self.assertNotIn(track['id'], seen_ids)
                seen_ids.add(track['id'])
                hist = track['history']
                self.assertEqual([o['lag'] for o in hist], sorted({o['lag'] for o in hist}))
                if track['trusted']:
                    self.assertGreaterEqual(track['confidence'], .60)
                    self.assertTrue(any(o['source']=='detector' for o in hist))
                    trusted += 1
                for obs in hist:
                    lag, idx = obs['lag'], obs['det_index']
                    self.assertIn(lag, (1, 2, 3))
                    self.assertEqual(obs['frame'], item['ids'][-1-lag])
                    self.assertEqual(obs['time_s'], item['times'][-1-lag])
                    self.assertIn(obs['gap'], (0, 1))
                    self.assertLessEqual(obs['cost'], .095)
                    self.assertLessEqual(max(map(abs, obs['fb_error'])), 2)
                    if idx is not None:
                        self.assertNotIn((lag, idx), used)
                        used.add((lag, idx))
                        self.assertEqual(obs['box'], record['detections'][-lag][idx]['box'])
                        self.assertGreaterEqual(obs['iou'], .4)
                    else:
                        self.assertEqual(obs['source'], 'patch')
                        self.assertIsNone(obs['box'][4])
        self.assertEqual((len(seen_ids), trusted), (203, 134))


if __name__ == '__main__':
    unittest.main()
