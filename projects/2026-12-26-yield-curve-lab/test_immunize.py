import unittest

from bond import Bond
from curve import SAMPLE, bootstrap, parse_quotes
from immunize import immunize, surplus
from shocks import SCENARIOS, effective_duration, parallel

SHORT, LONG = Bond(0.04, 3), Bond(0.045, 10)


class ImmunizeTests(unittest.TestCase):
    def setUp(self):
        self.curve = bootstrap(parse_quotes(SAMPLE))
        units = immunize(self.curve, 1000, 7, SHORT, LONG)
        self.holdings = list(zip(units, (SHORT, LONG)))

    def test_matches_value_and_duration(self):
        values = [n * self.curve.price(b) for n, b in self.holdings]
        self.assertAlmostEqual(sum(values), 1000 * self.curve.df(7))
        duration = sum(v * effective_duration(self.curve, b)
                       for v, (_, b) in zip(values, self.holdings)) / sum(values)
        self.assertAlmostEqual(duration, 7.0, places=5)

    def test_surplus_never_negative_under_parallel_shifts(self):
        for bp in (-300, -100, -1, 1, 100, 300):
            gain = surplus(self.curve, self.holdings, 1000, 7, parallel(bp * 1e-4))
            self.assertGreater(gain, 0.0, bp)

    def test_twist_can_still_lose(self):
        gains = [surplus(self.curve, self.holdings, 1000, 7, s)
                 for s in SCENARIOS.values()]
        self.assertLess(min(gains), -1.0)

    def test_infeasible_requests_rejected(self):
        for due, short, long in ((20, SHORT, LONG), (1, SHORT, LONG), (3, SHORT, SHORT)):
            with self.assertRaises(ValueError):
                immunize(self.curve, 1000, due, short, long)
        with self.assertRaises(ValueError):
            immunize(self.curve, -5, 7, SHORT, LONG)


if __name__ == "__main__":
    unittest.main()
