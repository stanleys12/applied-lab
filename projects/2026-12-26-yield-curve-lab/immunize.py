"""Immunize a single future liability with two bonds.

Match the liability's present value and duration, then check what happens to
surplus (assets - liability) when the curve moves. Durations are to parallel
shifts of continuously compounded zero rates, so the duration of a payment due
at T is exactly T.
"""
import argparse

from bond import Bond
from curve import SAMPLE, bootstrap, parse_quotes
from shocks import SCENARIOS, ShockedCurve, effective_duration


def immunize(curve, amount, due, short, long):
    """Units (per bond face) of `short` and `long` that match PV and duration."""
    if not (amount > 0 and due > 0):
        raise ValueError("liability amount and due date must be positive")
    pv = amount * curve.df(due)
    p1, p2 = curve.price(short), curve.price(long)
    d1, d2 = effective_duration(curve, short), effective_duration(curve, long)
    if abs(d2 - d1) < 1e-6:
        raise ValueError("the two bonds need different durations")
    weight_long = (due - d1) / (d2 - d1)
    if not -1e-6 <= weight_long <= 1 + 1e-6:
        raise ValueError(
            f"liability duration {due:g} is not between the bond durations "
            f"{min(d1, d2):.2f} and {max(d1, d2):.2f}: would need a short position")
    return (1 - weight_long) * pv / p1, weight_long * pv / p2


def surplus(curve, holdings, amount, due, shift):
    """Assets minus liability after `shift`; holdings is [(units, bond), ...]."""
    shocked = ShockedCurve(curve, shift)
    assets = sum(units * shocked.price(bond) for units, bond in holdings)
    return assets - amount * shocked.df(due)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Duration-match a liability")
    ap.add_argument("--amount", type=float, default=1_000_000)
    ap.add_argument("--due", type=float, default=7, help="years until payment")
    ap.add_argument("--short", default="0.04:3", help="coupon:years")
    ap.add_argument("--long", default="0.045:10", help="coupon:years")
    ap.add_argument("--par", default=SAMPLE, help="maturity:rate,...")
    args = ap.parse_args(argv)
    try:
        curve = bootstrap(parse_quotes(args.par))
        short, long = (Bond(*(float(x) for x in spec.split(":", 1)))
                       if ":" in spec else ap.error("bonds are coupon:years")
                       for spec in (args.short, args.long))
        units = immunize(curve, args.amount, args.due, short, long)
    except ValueError as exc:
        ap.error(str(exc))
    holdings = list(zip(units, (short, long)))
    pv = args.amount * curve.df(args.due)
    print(f"liability {args.amount:,.0f} due in {args.due:g}y, PV {pv:,.0f}")
    for n, bond in holdings:
        print(f"  hold {n * bond.face:12,.0f} face of {bond.coupon:.2%} {bond.years:g}y"
              f"  (value {n * curve.price(bond):12,.0f})")
    print("\nscenario          surplus: immunized   all-short    all-long")
    plans = [holdings] + [[(pv / curve.price(b), b)] for b in (short, long)]
    for name, shift in SCENARIOS.items():
        a, b, c = (surplus(curve, p, args.amount, args.due, shift) for p in plans)
        print(f"{name:17} {a:18,.0f} {b:11,.0f} {c:11,.0f}")
    print("\nOnly parallel shifts are covered; twists can still leave a shortfall.")
    print("The match drifts as time passes and yields move, so it needs rebalancing.")


if __name__ == "__main__":
    main()
