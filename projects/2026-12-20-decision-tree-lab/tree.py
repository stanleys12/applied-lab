"""CART decision-tree classifier from scratch (stdlib only)."""
import math
import random
from collections import Counter


def gini(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    return 1.0 - sum((c / n) ** 2 for c in Counter(labels).values())


def best_split(X, y, min_samples_leaf=1, features=None):
    """Return (feature, threshold, gain) maximising Gini gain, or None.

    Splits that would leave fewer than min_samples_leaf rows on a side are skipped.
    Only the column indices in `features` are searched (default: all).
    """
    n = len(y)
    parent = gini(y)
    best = None
    for f in range(len(X[0])) if features is None else features:
        order = sorted(range(n), key=lambda i: X[i][f])
        left, right = Counter(), Counter(y)
        for k in range(n - 1):
            i = order[k]
            left[y[i]] += 1
            right[y[i]] -= 1
            a, b = X[i][f], X[order[k + 1]][f]
            if a == b:
                continue  # cannot split between equal values
            nl, nr = k + 1, n - k - 1
            if nl < min_samples_leaf or nr < min_samples_leaf:
                continue
            gl = 1.0 - sum((c / nl) ** 2 for c in left.values())
            gr = 1.0 - sum((c / nr) ** 2 for c in right.values())
            gain = parent - (nl * gl + nr * gr) / n
            if best is None or gain > best[2] + 1e-12:
                best = (f, (a + b) / 2, gain)
    return best if best and best[2] > 1e-12 else None


class Node:
    def __init__(self, label, counts, feature=None, threshold=None, left=None, right=None):
        self.label, self.counts = label, counts
        self.feature, self.threshold, self.left, self.right = feature, threshold, left, right

    @property
    def is_leaf(self):
        return self.feature is None


def _majority(y):
    counts = Counter(y)
    # deterministic tie-break: highest count, then smallest label
    return min(counts, key=lambda c: (-counts[c], c)), dict(counts)


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, seed=0):
        if max_features not in (None, "sqrt") and (
                not isinstance(max_features, int) or max_features < 1):
            raise ValueError('max_features must be None, "sqrt" or an int >= 1')
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be >= 0")
        if min_samples_split < 2 or min_samples_leaf < 1:
            raise ValueError("min_samples_split >= 2 and min_samples_leaf >= 1 required")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.root = None

    def fit(self, X, y):
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        if isinstance(self.max_features, int) and self.max_features > len(X[0]):
            raise ValueError("max_features exceeds the number of columns")
        self._rng = random.Random(self.seed)
        self.root = self._grow(X, y, 0)
        return self

    def depth(self):
        def d(n):
            return 0 if n.is_leaf else 1 + max(d(n.left), d(n.right))
        return d(self.root)

    def _grow(self, X, y, depth):
        label, counts = _majority(y)
        can_split = (len(counts) > 1 and len(y) >= self.min_samples_split
                     and (self.max_depth is None or depth < self.max_depth))
        split = self._choose_split(X, y) if can_split else None
        if split is None:
            return Node(label, counts)
        f, t, _ = split
        li = [i for i in range(len(y)) if X[i][f] <= t]
        ri = [i for i in range(len(y)) if X[i][f] > t]
        return Node(label, counts, f, t,
                    self._grow([X[i] for i in li], [y[i] for i in li], depth + 1),
                    self._grow([X[i] for i in ri], [y[i] for i in ri], depth + 1))

    def _choose_split(self, X, y):
        if self.max_features is None:
            return best_split(X, y, self.min_samples_leaf)
        order = list(range(len(X[0])))
        self._rng.shuffle(order)
        k = max(1, math.isqrt(len(order))) if self.max_features == "sqrt" else self.max_features
        # if the sampled columns offer no split, fall back to the others
        return (best_split(X, y, self.min_samples_leaf, order[:k])
                or best_split(X, y, self.min_samples_leaf, order[k:]))

    def predict_one(self, x):
        node = self.root
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.label

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def render(self, names=None):
        names = names or [f"x{i}" for i in range(10_000)]
        out = []

        def walk(n, depth):
            pad = "  " * depth
            if n.is_leaf:
                out.append(f"{pad}-> {n.label} {n.counts}")
            else:
                out.append(f"{pad}if {names[n.feature]} <= {n.threshold:.3g}:")
                walk(n.left, depth + 1)
                out.append(f"{pad}else:")
                walk(n.right, depth + 1)

        walk(self.root, 0)
        return "\n".join(out)


# Tiny hand-made iris-like dataset: (petal_len, petal_wid) -> species
DEMO_X = [[1.4, .2], [1.3, .2], [1.5, .3], [1.6, .2], [4.7, 1.4], [4.5, 1.5],
          [4.9, 1.5], [4.0, 1.3], [6.0, 2.5], [5.9, 2.1], [5.6, 1.8], [5.1, 2.0],
          [4.8, 1.8], [5.0, 1.7]]
DEMO_Y = ["setosa"] * 4 + ["versicolor"] * 4 + ["virginica"] * 4 + ["virginica", "versicolor"]

if __name__ == "__main__":
    for kw in ({}, {"max_depth": 1}, {"min_samples_leaf": 5}):
        t = DecisionTree(**kw).fit(DEMO_X, DEMO_Y)
        acc = sum(p == y for p, y in zip(t.predict(DEMO_X), DEMO_Y)) / len(DEMO_Y)
        print(f"== {kw or 'defaults'}  depth={t.depth()}  train acc={acc:.2f}")
        print(t.render(["petal_len", "petal_wid"]))
