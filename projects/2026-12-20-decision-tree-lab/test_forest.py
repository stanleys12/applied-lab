import unittest
from forest import RandomForest
from tree import DecisionTree, best_split, DEMO_X, DEMO_Y
from evaluate import make_blobs, train_test_split, accuracy


class ForestTests(unittest.TestCase):
    def test_feature_restriction(self):
        X, y = [[0, 5], [1, 5], [8, 5], [9, 5]], [0, 0, 1, 1]
        self.assertEqual(best_split(X, y, features=[0])[0], 0)
        self.assertIsNone(best_split(X, y, features=[1]))
        # a tree sampling only the useless column still finds the informative one
        for seed in range(10):
            t = DecisionTree(max_features=1, seed=seed).fit(X, y)
            self.assertEqual(t.predict(X), y)

    def test_validation(self):
        for bad in (0, -1, "log2", 1.5):
            with self.assertRaises(ValueError):
                DecisionTree(max_features=bad)
        with self.assertRaises(ValueError):
            DecisionTree(max_features=3).fit(DEMO_X, DEMO_Y)
        with self.assertRaises(ValueError):
            RandomForest(n_trees=0)
        with self.assertRaises(ValueError):
            RandomForest().predict_one([1, 1])

    def test_deterministic_by_seed(self):
        a = RandomForest(10, seed=4).fit(DEMO_X, DEMO_Y)
        b = RandomForest(10, seed=4).fit(DEMO_X, DEMO_Y)
        self.assertEqual(a.predict(DEMO_X), b.predict(DEMO_X))
        self.assertEqual(a.oob_score, b.oob_score)

    def test_beats_single_tree_on_noisy_blobs(self):
        X, y = make_blobs()
        Xtr, ytr, Xte, yte = train_test_split(X, y)
        tree = DecisionTree().fit(Xtr, ytr)
        forest = RandomForest(50).fit(Xtr, ytr)
        self.assertGreater(accuracy(yte, forest.predict(Xte)),
                           accuracy(yte, tree.predict(Xte)))
        self.assertTrue(0.5 < forest.oob_score < 1.0)


if __name__ == "__main__":
    unittest.main()
