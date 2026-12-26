"""Bootstrap a discount curve from par rates, then price bonds off it.

A par rate for maturity T is the coupon that makes a T-year bond price at face.
Discount factors are interpolated log-linearly (constant forward rate between
pillars), including for coupon dates that fall between two quoted maturities.
"""
import argparse
import bisect
import math

from bond import Bond


class DiscountCurve:
    def __init__(self, times, dfs, freq=2):
        self.times, self.dfs, self.freq = list(times), list(dfs), freq

    def df(self, t):
        """Discount factor at t years; no extrapolation past the last pillar."""
        if not 0 <= t <= self.times[-1] + 1e-9:
            raise ValueError(f"t={t} is outside the curve (0 to {self.times[-1]})")
        i = min(bisect.bisect_left(self.times, t), len(self.times) - 1)
        t1 = self.times[i]
        t0, d0 = (self.times[i - 1], self.dfs[i - 1]) if i else (0.0, 1.0)
        w = (t - t0) / (t1 - t0)
        return d0 ** (1 - w) * self.dfs[i] ** w

    def zero_rate(self, t):
        """Zero-coupon rate to t, compounded at the curve frequency."""
        if t <= 0:
            raise ValueError("t must be positive")
        return self.freq * (self.df(t) ** (-1 / (self.freq * t)) - 1)

    def forward_rate(self, t1, t2):
        """Rate agreed today for borrowing from t1 to t2."""
        if not t1 < t2:
            raise ValueError("need t1 < t2")
        growth = self.df(t1) / self.df(t2)
        return self.freq * (growth ** (1 / (self.freq * (t2 - t1))) - 1)

    def price(self, bond):
        return sum(cf * self.df(t) for t, cf in bond.cashflows())


def bootstrap(par_quotes, freq=2):
    """Build a curve from [(maturity_years, par_rate), ...]."""
    quotes = sorted(par_quotes)
    if not quotes:
        raise ValueError("need at least one par quote")
    if len({t for t, _ in quotes}) != len(quotes):
        raise ValueError("duplicate maturity")
    times, dfs = [], []
    for maturity, rate in quotes:
        if not (math.isfinite(rate) and rate > -freq):
            raise ValueError(f"bad par rate at {maturity}y")
        # Only the dates are needed: a par rate may be negative, which Bond
        # would reject as a coupon.
        schedule = [t for t, _ in Bond(0.0, maturity, freq).cashflows()]

        def par_value(df_end):
            trial = DiscountCurve(times + [maturity], dfs + [df_end], freq)
            return rate / freq * sum(trial.df(t) for t in schedule) + df_end

        # Bisect for the DF that prices to par (par_value rises with df_end
        # for any realistic rate).
        lo, hi = 1e-12, 1.0
        while par_value(hi) < 1:
            hi *= 2
        if par_value(lo) >= 1:
            raise ValueError(
                f"no positive discount factor at {maturity}y: par rates imply arbitrage")
        for _ in range(200):
            mid = (lo + hi) / 2
            if par_value(mid) < 1:
                lo = mid
            else:
                hi = mid
        times.append(maturity)
        dfs.append((lo + hi) / 2)
    return DiscountCurve(times, dfs, freq)


def parse_quotes(text):
    """Parse 'maturity:rate,...' such as '1:0.04,2:0.042'."""
    try:
        return [(float(m), float(r)) for m, r in
                (item.split(":") for item in text.split(","))]
    except ValueError:
        raise ValueError(f"expected maturity:rate pairs, got {text!r}") from None


# Illustrative upward-sloping curve, not market data.
SAMPLE = "0.5:0.038,1:0.039,2:0.040,3:0.041,5:0.043,7:0.045,10:0.047,30:0.050"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bootstrap a zero curve from par rates")
    ap.add_argument("--par", default=SAMPLE, help="maturity:rate,... (default: sample)")
    ap.add_argument("--freq", type=int, default=2)
    args = ap.parse_args(argv)
    try:
        quotes = sorted(parse_quotes(args.par))
        curve = bootstrap(quotes, args.freq)
    except ValueError as exc:
        ap.error(str(exc))
    print("maturity     par      zero   forward  discount")
    previous = 0.0
    for t, par in quotes:
        print(f"{t:7.2f}y {par:8.3%} {curve.zero_rate(t):8.3%} "
              f"{curve.forward_rate(previous, t):8.3%} {curve.df(t):9.5f}")
        previous = t


if __name__ == "__main__":
    main()
