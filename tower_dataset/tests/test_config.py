import unittest

import numpy as np

from tower_dataset.config import resolve_config
from tower_dataset.sampling import sample


class ConfigTests(unittest.TestCase):
    def test_defaults_time_grid(self):
        c = resolve_config({"sampler": "stack"})
        self.assertEqual(c["export"], {"duration": 6.0, "fps": 1000, "aligned_fps": 25})
        self.assertEqual(c["physics"]["timestep"], 0.0005)

    def test_invalid_config_is_rejected(self):
        for patch in [
            {"sampler": "bullet"}, {"block_counts": [0]}, {"block_counts": [1, 1]},
            {"scenes_per_count": 0}, {"max_attempts": -1}, {"sead": 2},
            {"physics": {"mass": -1}}, {"physics": {"frictin": 0.5}},
            {"physics": {"condim": 3.0}},
            {"export": {"fps": 333}}, {"export": {"duration": 0.0001}},
            {"labels": {"allow": []}}, {"dataset_name": "../oops"},
            {"sampling": {"offset_x": {"type": "normal", "std": -1}}},
            {"sampling": {"offset_x": {"type": "uniform", "low": 2, "high": 1}}},
            {"sampling": {"offset_x": {"type": "choice", "values": [0, 1], "weights": [0, 0]}}},
            {"sampling": {"offset_x": {"type": "uniform", "low": 0, "high": float("inf")}}},
            {"sampling": {"offset_x": {"type": []}}},
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                resolve_config({"sampler": "stack", **patch})

    def test_overhang_constraints(self):
        for sampling in [{"yaw": {"type": "constant", "value": 1}},
                         {"sizes": [[1, 1, 0.7]]},
                         {"type_weights": [1, 2]},
                         {"type_sequence": [99]},
                         {"position_u": {"type": "uniform", "low": -1, "high": 1}}]:
            with self.subTest(sampling=sampling), self.assertRaises(ValueError):
                resolve_config({"sampler": "overhang", "sampling": sampling})

    def test_truncated_normal_is_not_clipped(self):
        rng = np.random.default_rng(42)
        spec = {"type": "normal", "mean": 0, "std": 1, "low": -0.2, "high": 0.2}
        values = np.array([sample(rng, spec) for _ in range(1000)])
        self.assertTrue(np.all(np.abs(values) < 0.2))
        self.assertLess(abs(values.mean()), 0.015)

    def test_choice_weights_and_reproducibility(self):
        spec = {"type": "choice", "values": [4, 9], "weights": [0, 1]}
        self.assertEqual(sample(np.random.default_rng(3), spec), 9)
        spec = {"type": "uniform", "low": -2, "high": 3}
        a, b = np.random.default_rng(5), np.random.default_rng(5)
        self.assertEqual([sample(a, spec) for _ in range(10)], [sample(b, spec) for _ in range(10)])

    def test_impossible_normal_has_bounded_failure(self):
        with self.assertRaises(ValueError):
            sample(np.random.default_rng(0), {"type": "normal", "mean": 0, "std": 1,
                                              "low": 100, "high": 101})
