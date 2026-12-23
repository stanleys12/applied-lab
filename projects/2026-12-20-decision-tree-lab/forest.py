"""Random forest: bagged CART trees with per-split feature subsampling."""
import random
from collections import Counter

from tree import DecisionTree
from evaluate import make_blobs, train_test_split, accuracy


def _vote(labels):
    counts = Counter(labels)
    return min(counts, key=lambda c: (-counts[c], c))


class RandomForest:
    def __init__(self, n_trees=50, max_features="sqrt", seed=0, **tree_params):
        if n_trees < 1:
            raise ValueError("n_trees must be >= 1")
        self.n_trees = n_trees
        self.max_features = max_features
        self.seed = seed
        self.tree_params = tree_params
        self.trees = []
        self.oob_score = None

    def fit(self, X, y):
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        rng = random.Random(self.seed)
        n = len(y)
        self.trees = []
        oob_votes = [[] for _ in range(n)]
        for _ in range(self.n_trees):
            sample = [rng.randrange(n) for _ in range(n)]  # with replacement
            tree = DecisionTree(max_features=self.max_features,
                                seed=rng.getrandbits(32), **self.tree_params)
            tree.fit([X[i] for i in sample], [y[i] for i in sample])
            self.trees.append(tree)
            for i in set(range(n)) - set(sample):
                oob_votes[i].append(tree.predict_one(X[i]))
        # out-of-bag: each row is judged only by trees that never saw it
        scored = [(y[i], _vote(v)) for i, v in enumerate(oob_votes) if v]
        self.oob_score = accuracy(*zip(*scored)) if scored else None
        return self

    def predict_one(self, x):
        if not self.trees:
            raise ValueError("call fit first")
        return _vote(t.predict_one(x) for t in self.trees)

    def predict(self, X):
        return [self.predict_one(x) for x in X]


if __name__ == "__main__":
    X, y = make_blobs()
    Xtr, ytr, Xte, yte = train_test_split(X, y)
    single = DecisionTree().fit(Xtr, ytr)
    print(f"single deep tree    test_acc={accuracy(yte, single.predict(Xte)):.3f}\n")
    print("trees  train_acc  oob_acc  test_acc")
    for n in (1, 5, 25, 100):
        f = RandomForest(n_trees=n).fit(Xtr, ytr)
        print(f"{n:>5}  {accuracy(ytr, f.predict(Xtr)):9.3f}  "
              f"{f.oob_score:7.3f}  {accuracy(yte, f.predict(Xte)):8.3f}")
