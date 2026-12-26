"""Fixed-coupon bond analytics: price, yield to maturity, duration, convexity.

Bonds are valued on a coupon date (no accrued interest). Rates are decimals
(0.05 = 5%) and yields compound at the coupon frequency.
"""
import argparse
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Bond:
    coupon: float          # annual coupon rate
    years: float           # time to maturity
    freq: int = 2          # coupons per year
    face: float = 100.0

    def __post_init__(self):
        if self.freq not in (1, 2, 4, 12):
            raise ValueError("freq must be 1, 2, 4 or 12")
        if not (math.isfinite(self.coupon) and self.coupon >= 0):
            raise ValueError("coupon must be a non-negative number")
        if not (math.isfinite(self.face) and self.face > 0):
            raise ValueError("face must be positive")
        if not 0 < self.years <= 100:
            raise ValueError("years must be in (0, 100]")
        n = self.years * self.freq
        if round(n) < 1 or abs(n - round(n)) > 1e-9:
            raise ValueError("years must be a whole number of coupon periods")

    def cashflows(self):
        """List of (time_in_years, amount)."""
        n = round(self.years * self.freq)
        cpn = self.face * self.coupon / self.freq
        return [(k / self.freq, cpn + (self.face if k == n else 0.0))
                for k in range(1, n + 1)]

    def _present_values(self, ytm):
        if ytm <= -self.freq:
            raise ValueError("yield must be greater than -freq")
        base = 1 + ytm / self.freq
        return [(t, cf * base ** -(t * self.freq)) for t, cf in self.cashflows()]

    def price(self, ytm):
        return sum(pv for _, pv in self._present_values(ytm))

    def yield_to_maturity(self, price):
        """Solve price(y) == price by bisection (price falls as yield rises)."""
        if not (math.isfinite(price) and price > 0):
            raise ValueError("price must be positive")

        def price_at(y):
            try:
                return self.price(y)
            except OverflowError:
                return math.inf

        lo, hi = 0.0, 1.0
        while price_at(lo) < price:           # negative yield: step toward -freq
            lo = (lo - self.freq) / 2
            if lo + self.freq < 1e-9:
                raise ValueError("price too high to solve for a yield")
        while price_at(hi) > price:
            hi *= 2
            if hi > 1e12:
                raise ValueError("price too low to solve for a yield")
        for _ in range(200):
            mid = (lo + hi) / 2
            if price_at(mid) > price:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def risk(self, ytm):
        """Macaulay duration, modified duration (years), convexity, DV01."""
        pvs = self._present_values(ytm)
        price = sum(pv for _, pv in pvs)
        base = 1 + ytm / self.freq
        macaulay = sum(t * pv for t, pv in pvs) / price
        convexity = (sum(t * (t + 1 / self.freq) * pv for t, pv in pvs)
                     / (price * base ** 2))
        modified = macaulay / base
        return {"macaulay": macaulay, "modified": modified,
                "convexity": convexity, "dv01": modified * price * 1e-4}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bond price / yield / risk calculator")
    ap.add_argument("--coupon", type=float, required=True, help="annual rate, e.g. 0.045")
    ap.add_argument("--years", type=float, required=True)
    ap.add_argument("--freq", type=int, default=2)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--yield", dest="ytm", type=float)
    group.add_argument("--price", type=float)
    args = ap.parse_args(argv)
    try:
        bond = Bond(args.coupon, args.years, args.freq)
        ytm = args.ytm if args.ytm is not None else bond.yield_to_maturity(args.price)
        price = bond.price(ytm)
        risk = bond.risk(ytm)
    except ValueError as exc:
        ap.error(str(exc))
    print(f"price              {price:10.4f}")
    print(f"yield to maturity  {ytm:10.4%}")
    print(f"Macaulay duration  {risk['macaulay']:10.4f} years")
    print(f"modified duration  {risk['modified']:10.4f}")
    print(f"convexity          {risk['convexity']:10.4f}")
    print(f"DV01 per 100 face  {risk['dv01']:10.4f}")


if __name__ == "__main__":
    main()
