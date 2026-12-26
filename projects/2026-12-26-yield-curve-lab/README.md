# yield-curve-lab

Fixed-income math from first principles, stdlib only: price a bond, build a
zero curve from market par rates, then measure how a portfolio reacts when the
curve moves. Educational; not investment advice.

## Roadmap

1. [x] Bond price, yield to maturity, duration, convexity, DV01
2. [ ] Bootstrap a zero curve from par rates
3. [ ] Curve shocks and key-rate durations
4. [ ] Nelson-Siegel curve fitting
5. [ ] Portfolio immunization (duration matching)

## Run

```sh
python3 bond.py --coupon 0.045 --years 10 --yield 0.05
python3 bond.py --coupon 0.045 --years 10 --price 98.5
python3 -m unittest -v
```

Bonds are valued on a coupon date (no accrued interest or day-count conventions).
