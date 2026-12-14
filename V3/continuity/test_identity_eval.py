"""Run with python3 -B -m unittest V3.continuity.test_identity_eval."""
import unittest

from . import identity_eval as ev


BOX = [90, 30, 120, 50]
OTHER = [150, 30, 190, 55]
STILL = [0.] * 8


class PairingTests(unittest.TestCase):
    def test_greedy_one_to_one_and_inclusive_threshold(self):
        shifted = [100, 30, 130, 50]
        self.assertEqual(ev.iou(BOX, shifted), .5)
        self.assertEqual(ev.match([BOX], [shifted]), {0: 0})
        self.assertEqual(ev.match([BOX, BOX, OTHER], [OTHER, BOX]), {0: 1, 2: 0})
        self.assertEqual(ev.match([BOX], [shifted, BOX]), {0: 1})
        self.assertEqual(ev.match([], [BOX]), {})

    def test_rotation_used_only_for_temporal_links(self):
        moved = ev.project(OTHER, 3.)
        self.assertLess(moved[0], OTHER[0])
        self.assertEqual(ev.match([OTHER], [moved]), {})
        self.assertEqual(ev.associate([OTHER], [moved], 3.), {0: 0})
        self.assertEqual(ev.associate([BOX], [], 1.), {})
        self.assertEqual(ev.associate([], [BOX], 1.), {})
        self.assertEqual(ev.associate([[0, 10, 12, 30]], [BOX], 5.), {})

    def test_ambiguous_links_rejected_on_either_side(self):
        self.assertEqual(ev.associate([BOX], [BOX, BOX], 0), {})
        self.assertEqual(ev.associate([BOX, BOX], [BOX], 0), {})
        self.assertIsNone(ev.best([.29]))
        self.assertIsNone(ev.best([.37, .28]))
        self.assertEqual(ev.best([.30]), 0)

    def test_switch_and_unlinked_are_distinct(self):
        matches = {0: 3, 1: 5}
        self.assertEqual(ev.classify(3, 3, {3: 3}, matches, matches), "continuous")
        self.assertEqual(ev.classify(3, 3, {5: 3}, matches, matches), "switch_risk")
        self.assertEqual(ev.classify(3, 3, {3: 5}, matches, matches), "switch_risk")
        self.assertEqual(ev.classify(3, 3, {3: 6}, matches, matches), "unlinked")
        self.assertEqual(ev.classify(3, None, {3: 5}, matches, matches), "miss")


class SegmentTests(unittest.TestCase):
    @staticmethod
    def score(values):
        real = [[BOX] for _ in range(8)]
        pred = [[BOX] if flag else [] for flag in values]
        return ev.window("test", "route", real, pred, STILL)["counts"]

    def test_gap_and_tail(self):
        c = self.score([False, True, True, False, True, True, False, False])
        self.assertEqual((c["real_pairs"], c["continuous_pairs"], c["missed_pairs"]), (7, 2, 5))
        self.assertEqual((c["late_start"], c["internal_gap"], c["tail_loss"]), (1, 1, 1))
        self.assertEqual((c["end_eligible"], c["end_loss"]), (1, 1))
        self.assertEqual((c["never"], c["full"]), (0, 0))

    def test_never_seen_and_last_frame_only(self):
        c = self.score([False] * 8)
        self.assertEqual((c["never"], c["internal_gap"], c["tail_loss"], c["end_eligible"]), (1, 0, 0, 0))
        c = self.score([False] * 7 + [True])
        self.assertEqual((c["never"], c["late_start"], c["end_eligible"]), (0, 1, 0))
        c = self.score([True] * 8)
        self.assertEqual((c["full"], c["continuous_pairs"], c["end_loss"]), (1, 7, 0))

    def test_reference_gaps_are_not_predicted_losses(self):
        frames = [[BOX], [BOX], [BOX], [], [BOX], [], [BOX], [BOX]]
        row = ev.window("test", "route", frames, frames, STILL)
        self.assertEqual([tr["start"] for tr in row["tracks"]], [1, 5, 7])
        c = row["counts"]
        self.assertEqual((c["real_pairs"], c["segments"], c["full"], c["end_eligible"]), (3, 1, 1, 0))

    def test_route_mean_and_empty_denominators(self):
        real, none = [[BOX]] * 8, [[]] * 8
        empty = ev.window("0", "excluded", none, none, STILL)
        self.assertIsNone(ev.group([empty])["route_mean"])
        self.assertIsNone(ev.group([empty])["rate"])
        rows = [ev.window("1", "a", real, real, STILL), ev.window("2", "a", real, real, STILL),
                ev.window("3", "b", real, none, STILL), empty]
        g = ev.group(rows)
        self.assertEqual((g["paired_routes"], g["paired_windows"]), (2, 3))
        self.assertEqual((g["rate"], g["route_mean"]), (2/3, .5))

    def test_review_scope(self):
        keys = {x["key"] for x in ev.REVIEW}
        rows = []
        for key in keys:
            manual, paths = ev.review_paths(key)
            rows.append(ev.window(key, "route", manual, [[]] * 8, STILL, paths))
        c = ev.group(rows)["pooled"]
        self.assertEqual((len(keys), c["real_boxes"], c["real_pairs"], c["segments"]), (6, 50, 42, 8))

    def test_invalid_window_and_detector(self):
        with self.assertRaises(ValueError):
            ev.window("short", "route", [[]] * 7, [[]] * 8, STILL)
        with self.assertRaises(ValueError):
            ev.boxes(dict(frames=[[dict(xyxy=BOX, score=.349, label="car")]]))


if __name__ == "__main__":
    unittest.main()
