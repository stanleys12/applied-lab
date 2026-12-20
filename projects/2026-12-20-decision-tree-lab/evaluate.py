"""Held-out evaluation: seeded split, accuracy, confusion matrix, depth sweep."""
import random
from collections import Counter

from tree import DecisionTree


def make_blobs(n_per_class=60, seed=0, noise=1.2):
    """Three overlapping 2-D gaussian classes, so deep trees overfit."""
    rng = random.Random(seed)
    centers = {"a": (0, 0), "b": (3, 1), "c": (1, 3.5)}
    X, y = [], []
    for label, (cx, cy) in centers.items():
        for _ in range(n_per_class):
            X.append([rng.gauss(cx, noise), rng.gauss(cy, noise)])
            y.append(label)
    return X, y


def train_test_split(X, y, test_fraction=0.3, seed=0):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1)")
    idx = list(range(len(y)))
    random.Random(seed).shuffle(idx)
    cut = max(1, int(len(idx) * test_fraction))
    test, train = idx[:cut], idx[cut:]
    if not train:
        raise ValueError("test_fraction leaves no training rows")
    pick = lambda ids: ([X[i] for i in ids], [y[i] for i in ids])
    return (*pick(train), *pick(test))


def accuracy(y_true, y_pred):
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("need equal-length, non-empty sequences")
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def confusion_matrix(y_true, y_pred):
    """Return (labels, matrix) with matrix[i][j] = count(true=labels[i], pred=labels[j])."""
    labels = sorted(set(y_true) | set(y_pred))
    pos = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in Counter(zip(y_true, y_pred)).items():
        m[pos[t[0]]][pos[t[1]]] = p
    return labels, m


def format_confusion(labels, m):
    w = max(len(str(l)) for l in labels + [str(v) for r in m for v in r]) + 1
    head = " " * w + "".join(f"{l:>{w}}" for l in labels) + "   <- predicted"
    rows = [f"{l:>{w}}" + "".join(f"{v:>{w}}" for v in r) for l, r in zip(labels, m)]
    return "\n".join([head] + rows)


def depth_sweep(Xtr, ytr, Xte, yte, depths):
    out = []
    for d in depths:
        t = DecisionTree(max_depth=d).fit(Xtr, ytr)
        out.append((d, accuracy(ytr, t.predict(Xtr)), accuracy(yte, t.predict(Xte))))
    return out


if __name__ == "__main__":
    X, y = make_blobs()
    Xtr, ytr, Xte, yte = train_test_split(X, y)
    print(f"train={len(ytr)} test={len(yte)}\n")
    print("depth  train_acc  test_acc")
    for d, tr, te in depth_sweep(Xtr, ytr, Xte, yte, [1, 2, 3, 4, 6, 10, None]):
        print(f"{str(d):>5}  {tr:9.3f}  {te:8.3f}")
    best = DecisionTree(max_depth=3).fit(Xtr, ytr)
    print("\nconfusion matrix (max_depth=3, test set):")
    print(format_confusion(*confusion_matrix(yte, best.predict(Xte))))
