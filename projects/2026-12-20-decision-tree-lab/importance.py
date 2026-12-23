"""Feature importance: impurity decrease (from the trees) vs permutation (from data)."""
import random

from tree import DecisionTree
from forest import RandomForest
from evaluate import make_blobs, train_test_split, accuracy


def _weighted_gini(node):
    """Gini impurity of a node multiplied by the number of rows in it."""
    n = sum(node.counts.values())
    return n - sum(c * c for c in node.counts.values()) / n


def _tree_importance(tree, n_features):
    totals = [0.0] * n_features

    def walk(node):
        if node.is_leaf:
            return
        totals[node.feature] += (_weighted_gini(node) - _weighted_gini(node.left)
                                 - _weighted_gini(node.right))
        walk(node.left)
        walk(node.right)

    walk(tree.root)
    s = sum(totals)
    return [t / s for t in totals] if s > 0 else totals


def impurity_importance(model, n_features):
    """Mean decrease in impurity, normalised to sum to 1 (all zeros if no splits).

    Cheap, but measured on training data: a continuous noise column still earns
    credit whenever a deep tree uses it to memorise rows.
    """
    trees = model.trees if isinstance(model, RandomForest) else [model]
    per_tree = [_tree_importance(t, n_features) for t in trees]
    totals = [sum(col) for col in zip(*per_tree)]
    s = sum(totals)
    return [t / s for t in totals] if s > 0 else totals


def permutation_importance(model, X, y, n_repeats=10, seed=0):
    """Mean drop in accuracy when one column is shuffled. Use held-out X, y."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    rng = random.Random(seed)
    base = accuracy(y, model.predict(X))
    out = []
    for f in range(len(X[0])):
        drop = 0.0
        for _ in range(n_repeats):
            column = [row[f] for row in X]
            rng.shuffle(column)
            shuffled = [row[:f] + [v] + row[f + 1:] for row, v in zip(X, column)]
            drop += base - accuracy(y, model.predict(shuffled))
        out.append(drop / n_repeats)
    return out


def add_noise_columns(X, k=2, seed=0):
    # Namespaced seed: a bare Random(seed) would replay the stream make_blobs used
    # for the same seed, so the "noise" would secretly encode the real features.
    rng = random.Random(f"noise-{seed}")
    return [list(row) + [rng.gauss(0, 1) for _ in range(k)] for row in X]


if __name__ == "__main__":
    X, y = make_blobs()
    X = add_noise_columns(X)
    Xtr, ytr, Xte, yte = train_test_split(X, y)
    names = ["x", "y", "noise_1", "noise_2"]
    for title, model in (("single deep tree", DecisionTree()),
                         ("random forest", RandomForest(100))):
        model.fit(Xtr, ytr)
        print(f"== {title}  test_acc={accuracy(yte, model.predict(Xte)):.3f}")
        print(f"{'feature':>8}  impurity  permutation(test)")
        for row in zip(names, impurity_importance(model, len(names)),
                       permutation_importance(model, Xte, yte)):
            print("{:>8}  {:8.3f}  {:17.3f}".format(*row))
