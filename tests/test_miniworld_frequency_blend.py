"""CPU contracts: spatial-only decomposition and fixed two-band inference inputs."""
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_miniworld_bridge_frequency_blend import decompose, blend_components, LOW_ALPHAS


class FrequencyBlendTests(unittest.TestCase):
    def test_identical_current_and_prediction_preserve_pixels(self):
        current = np.random.default_rng(17).integers(0, 256, (16, 24, 3), dtype=np.uint8)
        generated = np.repeat(current[None], 9, axis=0)
        for alpha in LOW_ALPHAS:
            output, _ = blend_components(decompose(generated, current), alpha)
            np.testing.assert_array_equal(output, generated)

    def test_spatial_constant_uses_low_frequency_coefficient(self):
        current = np.full((16, 24, 3), 20, np.uint8)
        generated = np.full((9, 16, 24, 3), 100, np.uint8)
        for alpha in LOW_ALPHAS:
            output, diagnostic = blend_components(decompose(generated, current), alpha)
            np.testing.assert_array_equal(output, np.full_like(generated, round(alpha * 100 + (1-alpha) * 20)))
            self.assertEqual(diagnostic["future_clipped_fraction"], 0.)

    def test_gaussian_does_not_mix_time_or_color(self):
        generated = np.zeros((9, 17, 19, 3), np.uint8)
        generated[4, 8, 9, 0] = 255
        _, _, low, _ = decompose(generated, np.zeros((17, 19, 3), np.uint8))
        self.assertEqual(low.dtype, np.float32)
        self.assertTrue(np.all(low[..., 1:] == 0))
        self.assertTrue(np.all(low[:4] == 0) and np.all(low[5:] == 0))
        self.assertGreater(float(low[4, 8, 8, 0]), 0)

    def test_no_adaptive_coefficients_or_float_input(self):
        generated = np.zeros((9, 16, 24, 3), np.uint8); current = generated[0]
        with self.assertRaises(ValueError): decompose(generated.astype(np.float32), current)
        for alpha in (.25, .6, 1.5, float("nan")):
            with self.assertRaises(ValueError): blend_components(decompose(generated, current), alpha)


if __name__ == "__main__": unittest.main()
