"""Temporal label gates, split isolation and exact replay-memory continuation."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.navdp_online_stream import make_plan, load_matured, ReplayMemory, validation_regressed


class FakeData:
    horizon = 24
    def __init__(self):
        self.records = [dict(scene=s, episode=e, camera='c', path=f'{s}/{e}/c',
                             split='train', frames=30) for s, e in [('a', 0), ('a', 1), ('b', 0)]]
        self.items = [(row, t) for row in range(3) for t in [1, 2, 3]]
        self.reads = []
    def __getitem__(self, index):
        self.reads.append(index)
        row, t = self.items[index]
        return {'token': f"{self.records[row]['path']}:{t}"}


class OnlineContracts(unittest.TestCase):
    def test_labels_cannot_be_loaded_early_or_cross_episode(self):
        d = FakeData(); plan = make_plan(d, 9)
        first = plan[0]
        with self.assertRaises(ValueError): load_matured(d, first, first['tick'] - 1)
        self.assertEqual(d.reads, [])
        value = load_matured(d, first, first['tick'])
        self.assertEqual(value['token'], first['token'])
        with self.assertRaises(ValueError): load_matured(d, dict(first, available_frame=23), first['tick'])
        with self.assertRaises(ValueError): load_matured(d, dict(first, available_frame=30), first['tick'])

    def test_order_scene_round_robin_and_split_isolation(self):
        d = FakeData(); plan = make_plan(d, 9)
        self.assertEqual([x['record'] for x in plan], [0, 0, 0, 2, 2, 2, 1, 1, 1])
        self.assertEqual([x['tick'] for x in plan], [25, 26, 27, 55, 56, 57, 85, 86, 87])
        self.assertEqual(len({x['index'] for x in plan}), 9)
        d.records[0]['split'] = 'val'
        with self.assertRaises(ValueError): make_plan(d, 9)
        with self.assertRaises(ValueError): load_matured(d, plan[0], 100)

    def test_reservoir_restore_matches_next_samples_and_replacements(self):
        a = ReplayMemory(list(range(8)), 12, 17)
        a.sample(4); a.add(list(range(8, 100)))
        b = ReplayMemory(list(range(8)), 12, 17); b.load_state_dict(a.state_dict())
        for start in range(100, 150, 5):
            self.assertEqual(a.sample(4), b.sample(4))
            a.add(list(range(start, start+5))); b.add(list(range(start, start+5)))
        self.assertEqual(a.state_dict(), b.state_dict())
        self.assertEqual(len(a.indices), 12)
        self.assertEqual(len(set(a.indices)), 12)

    def test_guard_uses_ade_and_fde(self):
        baseline = {'top1_ADE_m': 1., 'top1_FDE_m': 2.}
        self.assertFalse(validation_regressed(baseline, baseline, .05))
        self.assertTrue(validation_regressed(dict(baseline, top1_ADE_m=1.06), baseline, .05))
        self.assertTrue(validation_regressed(dict(baseline, top1_FDE_m=2.11), baseline, .05))


if __name__ == '__main__':
    unittest.main()
