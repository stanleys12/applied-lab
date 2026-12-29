"""Fit the Nelson-Siegel model to zero rates.

    y(t) = b0 + b1 * s(t/tau) + b2 * (s(t/tau) - exp(-t/tau)),
    s(x) = (1 - exp(-x)) / x

b0 is the long-run level, b0 + b1 the short rate, b2 the size of the hump and
tau where it sits. Rates here are continuously compounded. For a fixed tau the
model is linear in the betas, so we solve those by least squares and search
over tau alone.
"""
import argparse
import math
from dataclasses import dataclass

from curve import SAMPLE, bootstrap, parse_quotes

# With tau near the longest maturity the slope and curvature loadings become
# nearly collinear: the fit can gain a fraction of a bp using huge offsetting
# betas (even a negative long-run level). Capping tau keeps them interpretable.
TAU_MIN, TAU_MAX = 0.05, 10.0


def loadings(t, tau):
    x = t / tau
    slope = -math.expm1(-x) / x if x else 1.0
    return 1.0, slope, slope - math.exp(-x)


@dataclass(frozen=True)
class NelsonSiegel:
    b0: float
    b1: float
    b2: float
    tau: float

    def zero_rate(self, t):
        return sum(b * f for b, f in zip((self.b0, self.b1, self.b2),
                                         loadings(t, self.tau)))

    def df(self, t):
        return math.exp(-self.zero_rate(t) * t)


def solve(matrix, vector):
    """Gaussian elimination with partial pivoting."""
    n = len(vector)
    rows = [list(row) + [v] for row, v in zip(matrix, vector)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("singular system")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(col + 1, n):
            factor = rows[r][col] / rows[col][col]
            rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        rest = sum(rows[r][c] * out[c] for c in range(r + 1, n))
        out[r] = (rows[r][n] - rest) / rows[r][r]
    return out


def fit_betas(points, tau):
    """Least-squares betas for a fixed tau; returns (model, sum of squares)."""
    design = [loadings(t, tau) for t, _ in points]
    normal = [[sum(r[i] * r[j] for r in design) for j in range(3)] for i in range(3)]
    target = [sum(r[i] * y for r, (_, y) in zip(design, points)) for i in range(3)]
    model = NelsonSiegel(*solve(normal, target), tau)
    return model, sum((model.zero_rate(t) - y) ** 2 for t, y in points)


def fit(points, grid=80):
    """Fit [(maturity, zero_rate), ...]: log-spaced grid on tau, then refine."""
    if len({t for t, _ in points}) < 4:
        raise ValueError("need at least 4 distinct maturities")
    if not all(t > 0 and math.isfinite(t) and math.isfinite(y) for t, y in points):
        raise ValueError("maturities must be positive and rates finite")

    def error(tau):
        try:
            return fit_betas(points, tau)[1]
        except ValueError:
            return math.inf

    taus = [TAU_MIN * (TAU_MAX / TAU_MIN) ** (i / (grid - 1)) for i in range(grid)]
    errors = [error(tau) for tau in taus]
    best = min(range(grid), key=errors.__getitem__)
    lo, hi = taus[max(best - 1, 0)], taus[min(best + 1, grid - 1)]
    for _ in range(80):  # ternary search inside the bracketing grid cells
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if error(a) < error(b):
            hi = b
        else:
            lo = a
    tau = min((taus[best], (lo + hi) / 2), key=error)
    return fit_betas(points, tau)[0]


def curve_points(curve, maturities):
    """Continuously compounded zero rates read off a discount curve."""
    return [(t, -math.log(curve.df(t)) / t) for t in maturities]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit Nelson-Siegel to a par curve")
    ap.add_argument("--par", default=SAMPLE, help="maturity:rate,...")
    args = ap.parse_args(argv)
    try:
        quotes = sorted(parse_quotes(args.par))
        points = curve_points(bootstrap(quotes), [t for t, _ in quotes])
        model = fit(points)
    except ValueError as exc:
        ap.error(str(exc))
    print(f"level {model.b0:.4%}   slope {model.b1:.4%}   "
          f"curvature {model.b2:.4%}   tau {model.tau:.3f}y")
    print("maturity    zero    fitted   error (bp)")
    for t, y in points:
        fitted = model.zero_rate(t)
        print(f"{t:7.2f}y {y:8.3%} {fitted:8.3%} {(fitted - y) * 1e4:8.2f}")


if __name__ == "__main__":
    main()
