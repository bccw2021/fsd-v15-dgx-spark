#!/usr/bin/env python3
"""The added arm must equal the online 'fine' mode and must not touch the sealed five arms."""
import types
import unittest

from .schedule import ARMS, Options, options
from . import fine_ablation


class FineArmTests(unittest.TestCase):
    def test_arm_is_clean_cache_with_correction(self):
        self.assertEqual(fine_ablation.options("cache_velocity"), Options(True, True, False))
        self.assertTrue(fine_ablation.options("cache_velocity").clean)
        self.assertTrue(fine_ablation.options("cache_velocity").correction)
        self.assertFalse(fine_ablation.options("cache_velocity").dense)

    def test_matches_online_fine_exactly(self):
        self.assertEqual(fine_ablation.options("cache_velocity"), options("fine", True))

    def test_arm_is_not_part_of_the_sealed_benchmark(self):
        self.assertNotIn("cache_velocity", ARMS)
        self.assertEqual(len(ARMS), 5)

    def test_sealed_arms_are_passed_through(self):
        for mode in ARMS:
            self.assertEqual(fine_ablation.options(mode), ARMS[mode])

    def test_online_names_are_passed_through(self):
        for mode in ("fast", "fine", "dense"):
            self.assertEqual(fine_ablation.options(mode, True), options(mode, True))

    def test_offline_names_still_reject_online_lookup(self):
        with self.assertRaises(KeyError):
            fine_ablation.options("original", True)

    def test_install_routes_only_the_new_arm(self):
        module = types.SimpleNamespace(
            options=options,
            run=lambda mode: module.options(mode),
        )
        fine_ablation.install(module)
        self.assertIs(module._fine_original, options)
        self.assertEqual(module.run("cache_velocity"), fine_ablation.FINE)
        for mode in ARMS:
            self.assertEqual(module.run(mode), ARMS[mode])

    def test_install_is_idempotent(self):
        module = types.SimpleNamespace(options=options)
        fine_ablation.install(module)
        first = module._fine_original
        fine_ablation.install(module)
        self.assertIs(module._fine_original, first)
        self.assertIs(module.options, fine_ablation.options)


if __name__ == "__main__":
    unittest.main()
