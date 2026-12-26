import unittest

from bond import Bond


class BondTests(unittest.TestCase):
    def test_par_bond_prices_at_face(self):
        self.assertAlmostEqual(Bond(0.05, 10).price(0.05), 100.0)

    def test_zero_coupon_duration_equals_maturity(self):
        self.assertAlmostEqual(Bond(0.0, 7).risk(0.04)["macaulay"], 7.0)

    def test_yield_round_trip_including_negative(self):
        bond = Bond(0.03, 5)
        for y in (-0.01, 0.0, 0.03, 0.25, 1.5):
            self.assertAlmostEqual(bond.yield_to_maturity(bond.price(y)), y)

    def test_long_monthly_bond_does_not_overflow(self):
        bond = Bond(0.04, 100, freq=12)
        self.assertAlmostEqual(bond.yield_to_maturity(bond.price(0.02)), 0.02)

    def test_risk_matches_finite_differences(self):
        bond, y, h = Bond(0.045, 10), 0.05, 1e-4
        up, mid, down = bond.price(y + h), bond.price(y), bond.price(y - h)
        risk = bond.risk(y)
        self.assertAlmostEqual(risk["modified"], (down - up) / (2 * h * mid), places=5)
        self.assertAlmostEqual(risk["convexity"], (up + down - 2 * mid) / (h * h * mid), places=3)

    def test_invalid_inputs_rejected(self):
        for kwargs in ({"coupon": -0.01, "years": 5}, {"coupon": 0.05, "years": 1.3},
                       {"coupon": 0.05, "years": 0}, {"coupon": 0.05, "years": 1e-12},
                       {"coupon": 0.05, "years": 5, "freq": 3}):
            with self.assertRaises(ValueError):
                Bond(**kwargs)
        with self.assertRaises(ValueError):
            Bond(0.05, 5).yield_to_maturity(0)


if __name__ == "__main__":
    unittest.main()
