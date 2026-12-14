"""Run with python3 -B -m unittest V3.late.test_identity."""
import unittest

from V3.late import identity as ev


A = [10, 20, 40, 60]
B = [90, 40, 120, 80]
SHIFT = [10, 38, 40, 78]
W = dict(key="test", route="A", cutoff=10, request_deg=[0.]*8)


class MatchingTests(unittest.TestCase):
    def test_strict_precedes_near_and_prevents_double_credit(self):
        self.assertEqual(ev.assignments([SHIFT, A], [A]), ({1: 0}, {}))
        self.assertEqual(ev.assignments([A, A], [SHIFT, SHIFT]), ({}, {0: 0, 1: 1}))

    def test_inclusive_thresholds(self):
        a = [0, 0, 13, 13]
        self.assertEqual(ev.assignments([a], [[0, 0, 6.5, 13]]), ({0: 0}, {}))
        self.assertEqual(ev.assignments([a], [[0, 0, 3.9, 13]]), ({}, {0: 0}))
        self.assertEqual(ev.assignments([a], [[0, 0, 3.89, 13]]), ({}, {}))

    def test_offset_indices_and_changed_assignment(self):
        d = ev.diagnose(8, [A, B], [SHIFT, B], [A])
        self.assertEqual(d["gained"], [1])
        self.assertEqual(d["lost"], [0])
        self.assertEqual(d["low_or_absent"], [])
        near = d["near"][0]
        self.assertEqual((near["dx_px"], near["dy_px"]), (0, 18))
        self.assertEqual((near["pred_index"], near["real_index"]), (0, 0))

    def test_official_mismatch_rejected(self):
        bad = dict(t=8, real=1, predicted=1, matched=0, matched_loose=1, pairs=[])
        with self.assertRaisesRegex(ValueError, "disagrees"):
            ev.diagnose(8, [A], [A], [A], bad)

    def test_verified_but_off_position_still_counts_as_extra(self):
        official = dict(t=8, real=1, predicted=1, matched=0, matched_loose=1, pairs=[])
        d = ev.diagnose(8, [A], [SHIFT], [A], official)
        self.assertEqual((d["matched"], len(d["near"]), d["extra"]), (0, 1, [0]))


class LateTests(unittest.TestCase):
    def test_only_within_late_edges(self):
        frames = [[A]] * 8
        row = ev.measure(W, frames, frames, frames)
        self.assertEqual((row["counts"]["real_pairs"], row["late"]["counts"]["real_pairs"]), (7, 3))
        self.assertEqual(row["late"]["tracks"][0]["start"], 5)
        self.assertEqual(row["late"]["counts"]["end_eligible"], 1)
        self.assertEqual(row["late"]["counts"]["full"], 1)

    def test_late_end_eligibility_requires_prior_late_hit(self):
        frames = [[A]] * 8
        row = ev.measure(W, frames, [[A]]*4+[[]]*4, frames)
        self.assertEqual((row["counts"]["end_loss"], row["counts"]["end_eligible"]), (1, 1))
        late = row["late"]["counts"]
        self.assertEqual((late["end_loss"], late["end_eligible"], late["never"]), (0, 0, 1))
        self.assertEqual(ev.summary([row], True)["end"]["real"], 1)

    def test_late_reference_gaps_and_segment_minimum(self):
        frames = [[A]]*5 + [[]] + [[A]]*2
        row = ev.measure(W, frames, frames, frames)
        self.assertEqual((row["late"]["counts"]["segments"], row["late"]["counts"]["real_pairs"]), (0, 1))
        self.assertEqual(ev.summary([row], True)["end"]["recall"], 1.)

    def test_manual_review_retains_per_frame_indices(self):
        paths = [(1, [0, 0, 0], "early"), (2, [0, 1, 2, 1, 0], "late"), (5, [1, 1, 2], "end")]
        self.assertEqual(ev.late_paths(paths), [(4, [2, 1, 0], "late"), (5, [1, 1, 2], "end")])

    def test_route_mean_excludes_empty_frames(self):
        real = [[A]]*8
        a, b = ev.measure(W, real, real, real), ev.measure(dict(W, route="B"), real, [[]]*8, real)
        empty = ev.measure(dict(W, route="C"), [[]]*8, real, real)
        s = ev.summary([a, a, b, empty], True)
        self.assertIsNone(s["late"]["detection"]["precision"])
        self.assertEqual((s["end"]["route_mean"], s["end"]["recall"]), (.5, 2/3))
        self.assertIsNone(ev.summary([empty], True)["end"]["route_mean"])

    def test_all_reviewed_and_large_right_denominators(self):
        all_rows, right = [], []
        for key in sorted({tr["key"] for tr in ev.original.REVIEW}):
            real, paths = ev.original.review_paths(key)
            w = ev.measure(dict(W, key=key), real, [[]]*8, [[]]*8, paths=paths)
            all_rows.append(w)
            if key in {"curve-01", "curve-03", "curve-05", "curve-07"}:
                right.append(w)
        s = ev.summary(right, True)
        self.assertEqual(ev.summary(all_rows, True)["pooled"]["real_pairs"], 42)
        self.assertEqual((s["pooled"]["real_pairs"], s["late"]["pooled"]["real_pairs"]), (28, 13))


if __name__ == "__main__":
    unittest.main()
