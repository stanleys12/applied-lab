import unittest
from importance import impurity_importance, permutation_importance, add_noise_columns
from forest import RandomForest
from tree import DecisionTree
from evaluate import make_blobs, train_test_split

# column 0 decides the label, column 1 is constant
X = [[i, 7] for i in range(20)]
y = [int(i >= 10) for i in range(20)]


class ImportanceTests(unittest.TestCase):
    def test_only_informative_column_gets_credit(self):
        for model in (DecisionTree().fit(X, y), RandomForest(10).fit(X, y)):
            self.assertEqual(impurity_importance(model, 2), [1.0, 0.0])
            perm = permutation_importance(model, X, y)
            self.assertGreater(perm[0], 0.2)
            self.assertEqual(perm[1], 0.0)

    def test_stump_without_splits_is_all_zero(self):
        t = DecisionTree(max_depth=0).fit(X, y)
        self.assertEqual(impurity_importance(t, 2), [0.0, 0.0])

    def test_permutation_leaves_input_untouched_and_validates(self):
        before = [row[:] for row in X]
        model = DecisionTree().fit(X, y)
        permutation_importance(model, X, y)
        self.assertEqual(X, before)
        with self.assertRaises(ValueError):
            permutation_importance(model, X, y, n_repeats=0)

    def test_noise_is_independent_of_blob_features(self):
        data, _ = make_blobs()  # same default seed as add_noise_columns
        rows = add_noise_columns(data)
        n = len(rows)
        for noise in (2, 3):
            for real in (0, 1):
                a, b = [r[real] for r in rows], [r[noise] for r in rows]
                ma, mb = sum(a) / n, sum(b) / n
                cov = sum((p - ma) * (q - mb) for p, q in zip(a, b))
                norm = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
                self.assertLess(abs(cov / norm), 0.25)

    def test_noise_ranks_below_signal(self):
        data, labels = make_blobs()
        Xtr, ytr, Xte, yte = train_test_split(add_noise_columns(data), labels)
        model = RandomForest(30).fit(Xtr, ytr)
        for scores in (impurity_importance(model, 4),
                       permutation_importance(model, Xte, yte)):
            self.assertGreater(min(scores[:2]), max(scores[2:]))


if __name__ == "__main__":
    unittest.main()
