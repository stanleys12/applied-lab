"""Curve shocks, effective duration and key-rate durations.

A shock is a function t -> change in the continuously compounded zero rate,
so a shocked discount factor is df(t) * exp(-shift(t) * t).
"""
import argparse
import math

from bond import Bond
from curve import SAMPLE, bootstrap, parse_quotes

BP = 1e-4


class ShockedCurve:
    def __init__(self, base, shift):
        self.base, self.shift = base, shift

    def df(self, t):
        return self.base.df(t) * math.exp(-self.shift(t) * t)

    def price(self, bond):
        return sum(cf * self.df(t) for t, cf in bond.cashflows())


def parallel(size):
    return lambda t: size


def twist(short, long, start=2.0, end=10.0):
    """Shift `short` up to `start`, `long` from `end`, linear in between."""
    if not start < end:
        raise ValueError("need start < end")

    def shift(t):
        w = min(max((t - start) / (end - start), 0.0), 1.0)
        return (1 - w) * short + w * long
    return shift


def key_rate(keys, i, size):
    """Tent-shaped bump at keys[i]; the first and last stay flat outwards.

    The tents for all keys add up to a parallel shift of `size`.
    """
    if not keys or list(keys) != sorted(set(keys)):
        raise ValueError("keys must be non-empty, increasing and unique")

    def shift(t):
        k = keys[i]
        if t == k:
            return size
        j = i - 1 if t < k else i + 1
        if not 0 <= j < len(keys):
            return size
        return size * max(0.0, (t - keys[j]) / (k - keys[j]))
    return shift


def sensitivity(curve, bond, shift_of, h=BP):
    """Duration to the shock family shift_of(size), by central difference."""
    up = ShockedCurve(curve, shift_of(h)).price(bond)
    down = ShockedCurve(curve, shift_of(-h)).price(bond)
    return (down - up) / (2 * h * curve.price(bond))


def effective_duration(curve, bond):
    return sensitivity(curve, bond, parallel)


def key_rate_durations(curve, bond, keys):
    return [sensitivity(curve, bond, lambda s, i=i: key_rate(keys, i, s))
            for i in range(len(keys))]


SCENARIOS = {
    "parallel +100bp": parallel(100 * BP),
    "parallel -100bp": parallel(-100 * BP),
    "bear steepener": twist(0.0, 50 * BP),
    "bull steepener": twist(-50 * BP, 0.0),
    "bear flattener": twist(50 * BP, 0.0),
    "bull flattener": twist(0.0, -50 * BP),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Shock a curve and reprice a bond")
    ap.add_argument("--coupon", type=float, default=0.045)
    ap.add_argument("--years", type=float, default=10)
    ap.add_argument("--par", default=SAMPLE, help="maturity:rate,...")
    ap.add_argument("--keys", default="2,5,10,30", help="key-rate tenors in years")
    args = ap.parse_args(argv)
    try:
        curve = bootstrap(parse_quotes(args.par))
        bond = Bond(args.coupon, args.years)
        keys = [float(k) for k in args.keys.split(",")]
        krd = key_rate_durations(curve, bond, keys)
        price = curve.price(bond)
    except ValueError as exc:
        ap.error(str(exc))
    print(f"price {price:.4f}   effective duration {effective_duration(curve, bond):.4f}")
    print("\nkey-rate durations")
    for k, d in zip(keys, krd):
        print(f"  {k:6.2f}y {d:8.4f}")
    print(f"  {'sum':>7} {sum(krd):8.4f}")
    print("\nscenario            price     change")
    for name, shift in SCENARIOS.items():
        shocked = ShockedCurve(curve, shift).price(bond)
        print(f"{name:17} {shocked:9.4f} {shocked / price - 1:+9.3%}")


if __name__ == "__main__":
    main()
