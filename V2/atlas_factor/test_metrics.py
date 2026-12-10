"""Synthetic diagnostics for the scoring wrapper. No model or training data required."""
import unittest
import numpy as np

from .metrics import (LOCKED, SCHEDULE, angle_summary, camera_path, digest, gate,
                      measure, names, paired_score, static_errors, verify_arm)


class FactorMetrics(unittest.TestCase):
    def setUp(self):
        self.poses = camera_path("pan_left", 61)
        self.K = np.array([[650., 0., 223.5], [0., 650., 127.5], [0., 0., 1.]])

    def test_cli_selection(self):
        self.assertEqual(names(["no_pan,outside", "both"]), ["no_pan", "outside", "both"])
        for value in (["a", "a"], ["../original"], [""]):
            with self.assertRaises(ValueError):
                names(value)

    def test_missing_angle_is_not_zero(self):
        rows = [dict(i=i, lk_yaw_deg=-.48, requested_yaw_deg=-.5) for i in range(1, 61)]
        result = angle_summary(rows)
        self.assertAlmostEqual(result["lk_apparent_total_deg"], -28.8)
        self.assertEqual(result["requested_total_deg"], -30)
        rows[22]["lk_yaw_deg"] = None
        self.assertIsNone(angle_summary(rows)["lk_apparent_total_deg"])
        with self.assertRaises(ValueError):
            angle_summary(rows[1:])

    def test_pan_only_and_exclude_zero(self):
        src = np.zeros((256, 448, 3), np.uint8)
        rgb = np.zeros((61, 256, 448, 3), np.uint8)
        rgb[0] = 255
        rgb[1:9] = 8
        rgb[-8:] = 16
        result = static_errors(rgb, src, self.K, self.poses)
        self.assertEqual(result["first8"], 8)
        self.assertEqual(result["last8"], 16)
        self.assertEqual(result["mean"], 3.2)
        self.assertEqual(result["valid"], 60)
        self.assertIsNone(static_errors(rgb, src, self.K, camera_path("orbit_right", 61)))

    def test_origin_and_integrity(self):
        image = np.zeros((1, 256, 448, 3), np.uint8)
        rgb = np.broadcast_to(image, (61, 256, 448, 3))
        meta = {name: "same" for name in LOCKED}
        meta.update(trajectory="pan_left", input_sha=digest(image), rgb_sha=digest(rgb),
                    pose_sha=digest(self.poses), frames=61, fps=10, first_last_s=6, history=1,
                    trace={name: 1 for name in SCHEDULE})
        def verify(changed):
            verify_arm("test", changed, meta, rgb, self.poses, self.K, image, self.K, "pan_left")
        verify(meta)
        for corrupted in (dict(meta, noise_sha="x"), dict(meta, trace=dict(meta["trace"], cfg=4)),
                          dict(meta, rgb_sha="x")):
            with self.assertRaises(ValueError):
                verify(corrupted)

    def test_extra_factor_masks_match_native_recalculation(self):
        K = np.array([[126., 0., 79.5], [0., 126., 47.5], [0., 0., 1.]])
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(96, 160, 3), dtype=np.uint8)
        clips = [np.stack([np.roll(img, n*i, axis=1) for i in range(61)]) for n in (4, 2, 3)]
        _, mask_base = measure(clips[0], self.poses, K, store=True)
        ref, mask_ref = measure(clips[1], self.poses, K, mask_base, store=True)
        cand, mask_cand = measure(clips[2], self.poses, K, mask_base, store=True)
        scored = paired_score(cand, ref, mask_cand, mask_ref, self.poses, K)
        direct, _ = measure(clips[2], self.poses, K, mask_ref)
        direct["gate"] = gate(direct, ref)
        self.assertEqual(scored, direct)
        self.assertNotEqual(scored["summary"]["common_coverage"], cand["summary"]["common_coverage"])


if __name__ == "__main__":
    unittest.main()
