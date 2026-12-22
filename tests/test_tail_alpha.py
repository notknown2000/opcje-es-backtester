import unittest

import numpy as np

from taleb_kurtosis.power_law import anchor_slope, put_shape, relative_put_price
from taleb_kurtosis.tail_alpha import (
    anchor_market_slope, elasticity, implied_alpha, local_alpha, shape,
)


class TailAlphaTests(unittest.TestCase):
    def test_vectorized_kernel_matches_shared_kernel(self):
        k = np.concatenate([np.linspace(1e-7, 1e-5, 5), np.linspace(.01, .97, 60)])
        for alpha in [1.01, 1.8, 2.75, 3., 6.]:
            np.testing.assert_allclose(shape(k, alpha), put_shape(k, 1., alpha), rtol=1e-10)

    def test_implied_alpha_recovers_kernel_exponent(self):
        strikes = np.array([20., 45., 60., 69.])
        for alpha in [1.2, 2., 2.75, 3.5, 9.]:
            prices = relative_put_price(strikes, 100, 70, 2.5, alpha)
            np.testing.assert_allclose(implied_alpha(strikes, 100, 70, 2.5, prices), alpha, rtol=1e-9)

    def test_implied_alpha_is_nan_outside_domain_or_bracket(self):
        result = implied_alpha(np.array([80., 50., 50., 50.]), 100, 70, 2.,
                               np.array([1., 0., 3., 1e-30]))
        self.assertTrue(np.isnan(result).all())
        self.assertTrue(np.isnan(implied_alpha(np.array([50.]), 100, 120, 2., np.array([1.]))).all())

    def test_dearer_far_put_means_fatter_tail(self):
        base = relative_put_price(np.array([50.]), 100, 70, 2., 3.)
        low, mid, high = implied_alpha(np.array([50.] * 3), 100, 70, 2., base * np.array([1.2, 1., .8]))
        self.assertLess(low, mid)
        self.assertLess(mid, high)

    def test_local_alpha_inverts_anchor_slope(self):
        for alpha in [1.3, 2., 2.75, 4., 8.]:
            slope = anchor_slope(100, 70, 2., alpha)
            self.assertAlmostEqual(local_alpha(100, 70, 2., slope), alpha, places=9)
        self.assertTrue(np.isnan(local_alpha(100, 70, 2., -1.)))
        self.assertTrue(np.isnan(local_alpha(100, 70, 2., np.nan)))

    def test_elasticity_increasing_in_alpha(self):
        alphas = np.linspace(1.01, 15, 300)
        for k in [.2, .6, .9, .98]:
            self.assertTrue((np.diff(elasticity(k, alphas)) > 0).all())

    def test_central_secant_slope(self):
        strikes = np.array([60., 65., 70., 75.])
        prices = relative_put_price(np.minimum(strikes, 70), 100, 70, 2., 3.)
        self.assertTrue(np.isnan(anchor_market_slope(strikes, prices, 0)))
        self.assertTrue(np.isnan(anchor_market_slope(strikes, prices, 3)))
        self.assertAlmostEqual(anchor_market_slope(strikes, prices, 1), (prices[2] - prices[0]) / 10)


if __name__ == "__main__":
    unittest.main()
