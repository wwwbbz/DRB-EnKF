import unittest

from exp.bias_observation_error import bias_observation_error_std
from exp.residual_ar import fit_residual_ar1


class ResidualComponentsTest(unittest.TestCase):
    def test_ar1_recovers_exact_decay(self):
        rho, process_std = fit_residual_ar1([8, 4, 2, 1])
        self.assertAlmostEqual(rho, 0.5)
        self.assertAlmostEqual(process_std, 0.0)

    def test_ar1_requires_three_samples(self):
        with self.assertRaises(ValueError):
            fit_residual_ar1([8, 4])

    def test_observation_error_uses_relative_magnitude(self):
        self.assertAlmostEqual(bias_observation_error_std(-100, 10, 0.02), 0.09)

    def test_observation_error_has_a_normalized_floor(self):
        self.assertAlmostEqual(bias_observation_error_std(0, 10, 0.02), 0.0225)
