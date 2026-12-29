import unittest

from curve import SAMPLE, bootstrap, parse_quotes
from nelson_siegel import NelsonSiegel, curve_points, fit, solve

MATURITIES = [0.5, 1, 2, 3, 5, 7, 10, 20, 30]


class NelsonSiegelTests(unittest.TestCase):
    def test_recovers_known_parameters(self):
        truth = NelsonSiegel(0.05, -0.02, 0.015, 2.5)
        model = fit([(t, truth.zero_rate(t)) for t in MATURITIES])
        for name in ("b0", "b1", "b2", "tau"):
            self.assertAlmostEqual(getattr(model, name), getattr(truth, name), places=4)

    def test_limits(self):
        model = NelsonSiegel(0.05, -0.02, 0.015, 2.0)
        self.assertAlmostEqual(model.zero_rate(1e-8), 0.03)    # short rate
        self.assertAlmostEqual(model.zero_rate(1e6), 0.05)     # long-run level
        self.assertEqual(model.df(0), 1.0)

    def test_sample_curve_fits_within_a_few_bp(self):
        curve = bootstrap(parse_quotes(SAMPLE))
        points = curve_points(curve, MATURITIES)
        model = fit(points)
        worst = max(abs(model.zero_rate(t) - y) for t, y in points)
        self.assertLess(worst, 5e-4)
        # Regression: an unbounded search gave a -4.6% long-run level here.
        self.assertTrue(0.03 < model.b0 < 0.07, model)
        self.assertTrue(0.02 < model.b0 + model.b1 < 0.05, model)

    def test_solver_needs_pivoting_and_rejects_singular(self):
        self.assertEqual(solve([[0, 1], [1, 0]], [2, 3]), [3, 2])
        with self.assertRaises(ValueError):
            solve([[1, 1], [1, 1]], [1, 2])

    def test_too_few_or_bad_points_rejected(self):
        with self.assertRaises(ValueError):
            fit([(1, 0.03), (2, 0.03), (3, 0.03)])
        with self.assertRaises(ValueError):
            fit([(0, 0.03), (1, 0.03), (2, 0.03), (3, 0.03)])


if __name__ == "__main__":
    unittest.main()
