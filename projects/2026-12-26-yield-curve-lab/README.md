# yield-curve-lab

Fixed-income math from first principles, stdlib only: price a bond, build a
zero curve from market par rates, then measure how a portfolio reacts when the
curve moves. Educational; not investment advice.

## Roadmap

1. [x] Bond price, yield to maturity, duration, convexity, DV01
2. [x] Bootstrap a zero curve from par rates
3. [x] Curve shocks and key-rate durations
4. [x] Nelson-Siegel curve fitting
5. [x] Portfolio immunization (duration matching)

## Run

```sh
python3 bond.py --coupon 0.045 --years 10 --yield 0.05
python3 bond.py --coupon 0.045 --years 10 --price 98.5
python3 curve.py                                  # sample curve (illustrative)
python3 curve.py --par 1:0.04,2:0.042,5:0.045     # your own maturity:par quotes
python3 shocks.py --coupon 0.045 --years 10       # scenarios and key-rate durations
python3 nelson_siegel.py                          # fit level/slope/curvature/tau
python3 immunize.py --amount 1000000 --due 7      # duration-match a liability
python3 -m unittest -v
```

Price a bond off the bootstrapped curve:

```python
from bond import Bond
from curve import bootstrap

curve = bootstrap([(1, 0.04), (2, 0.042), (5, 0.045)])
price = curve.price(Bond(coupon=0.06, years=3))
print(price, curve.zero_rate(3), curve.forward_rate(2, 3))
```

Discount factors are interpolated log-linearly between quoted maturities (a
constant forward rate in each gap), and the curve does not extrapolate.

Bonds are valued on a coupon date (no accrued interest or day-count conventions).

Shocks move continuously compounded zero rates. Key-rate bumps are tent shaped and
add up to a parallel shift, so key-rate durations sum to effective duration.
