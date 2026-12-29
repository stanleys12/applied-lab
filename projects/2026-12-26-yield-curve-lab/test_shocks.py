import unittest

from bond import Bond
from curve import SAMPLE, bootstrap, parse_quotes
from shocks import (ShockedCurve, effective_duration, key_rate,
                    key_rate_durations, parallel, twist)

KEYS = [2, 5, 10, 30]


class ShockTests(unittest.TestCase):
    def setUp(self):
        self.curve = bootstrap(parse_quotes(SAMPLE))

    def test_tents_add_up_to_parallel(self):
        tents = [key_rate(KEYS, i, 1.0) for i in range(len(KEYS))]
        for t in (0.5, 2, 3.5, 5, 7, 10, 20, 30, 40):
            self.assertAlmostEqual(sum(s(t) for s in tents), 1.0)

    def test_key_rate_durations_sum_to_effective_duration(self):
        bond = Bond(0.045, 10)
        krd = key_rate_durations(self.curve, bond, KEYS)
        self.assertAlmostEqual(sum(krd), effective_duration(self.curve, bond), places=5)
        self.assertAlmostEqual(krd[-1], 0.0)     # nothing paid past 10y

    def test_zero_coupon_bond_loads_on_its_own_tenor(self):
        krd = key_rate_durations(self.curve, Bond(0.0, 5), KEYS)
        for got, want in zip(krd, [0, 5, 0, 0]):
            self.assertAlmostEqual(got, want, places=5)

    def test_shock_direction_and_twist_shape(self):
        bond = Bond(0.045, 10)
        up = ShockedCurve(self.curve, parallel(0.01)).price(bond)
        self.assertLess(up, self.curve.price(bond))
        shift = twist(-1.0, 1.0)
        self.assertEqual((shift(1), shift(6), shift(20)), (-1.0, 0.0, 1.0))

    def test_bad_inputs_rejected(self):
        with self.assertRaises(ValueError):
            key_rate([5, 2], 0, 0.01)
        with self.assertRaises(ValueError):
            twist(0, 0, start=5, end=5)


if __name__ == "__main__":
    unittest.main()
