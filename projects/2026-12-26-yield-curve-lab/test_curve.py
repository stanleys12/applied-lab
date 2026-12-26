import unittest

from bond import Bond
from curve import SAMPLE, bootstrap, parse_quotes


class CurveTests(unittest.TestCase):
    def test_flat_par_curve_gives_flat_zero_and_forward_rates(self):
        curve = bootstrap([(1, 0.04), (5, 0.04), (10, 0.04)])
        for t in (0.25, 1, 3.5, 10):
            self.assertAlmostEqual(curve.zero_rate(t), 0.04)
        self.assertAlmostEqual(curve.forward_rate(2, 7), 0.04)

    def test_every_input_bond_reprices_to_par(self):
        quotes = parse_quotes(SAMPLE)
        curve = bootstrap(quotes)
        for maturity, rate in quotes:
            self.assertAlmostEqual(curve.price(Bond(rate, maturity)), 100.0)

    def test_upward_par_curve_puts_zeros_above_par(self):
        curve = bootstrap([(1, 0.03), (5, 0.04), (10, 0.05)])
        self.assertGreater(curve.zero_rate(10), 0.05)

    def test_negative_rates_give_discount_factors_above_one(self):
        curve = bootstrap([(1, -0.005), (2, -0.003)])
        self.assertGreater(curve.df(1), 1.0)
        self.assertAlmostEqual(curve.zero_rate(1), -0.005)

    def test_bad_inputs_rejected(self):
        for quotes in ([], [(1, 0.03), (1, 0.04)], [(1.25, 0.03)],
                       [(1, 0.0), (30, 0.9)]):
            with self.assertRaises(ValueError):
                bootstrap(quotes)
        with self.assertRaises(ValueError):
            parse_quotes("1:0.03,oops")

    def test_no_extrapolation(self):
        curve = bootstrap([(2, 0.04)])
        with self.assertRaises(ValueError):
            curve.df(3)


if __name__ == "__main__":
    unittest.main()
