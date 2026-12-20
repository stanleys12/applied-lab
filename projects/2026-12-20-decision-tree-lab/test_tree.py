import unittest
from tree import gini, best_split, DecisionTree, DEMO_X, DEMO_Y


class TreeTests(unittest.TestCase):
    def test_gini(self):
        self.assertEqual(gini([]), 0.0)
        self.assertEqual(gini(["a", "a"]), 0.0)
        self.assertAlmostEqual(gini(["a", "b"]), 0.5)

    def test_best_split_perfect(self):
        f, t, gain = best_split([[1], [2], [8], [9]], [0, 0, 1, 1])
        self.assertEqual((f, t), (0, 5.0))
        self.assertAlmostEqual(gain, 0.5)

    def test_no_split_on_constant_feature(self):
        self.assertIsNone(best_split([[1], [1]], [0, 1]))

    def test_xor_is_greedy_blind_spot(self):
        # No single split has positive gain on XOR, so greedy CART stays a leaf.
        X, y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]
        self.assertTrue(DecisionTree().fit(X, y).root.is_leaf)

    def test_fit_memorises_two_feature_data(self):
        X, y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 0, 1, 1]
        self.assertEqual(DecisionTree().fit(X, y).predict(X), y)

    def test_demo_and_errors(self):
        t = DecisionTree().fit(DEMO_X, DEMO_Y)
        self.assertEqual(t.predict(DEMO_X), DEMO_Y)
        with self.assertRaises(ValueError):
            DecisionTree().fit([], [])

    def test_max_depth(self):
        self.assertTrue(DecisionTree(max_depth=0).fit(DEMO_X, DEMO_Y).root.is_leaf)
        self.assertEqual(DecisionTree(max_depth=1).fit(DEMO_X, DEMO_Y).depth(), 1)
        self.assertEqual(DecisionTree().fit(DEMO_X, DEMO_Y).depth(), 2)

    def test_min_samples_leaf_respected(self):
        t = DecisionTree(min_samples_leaf=5).fit(DEMO_X, DEMO_Y)

        def leaves(n):
            return [n] if n.is_leaf else leaves(n.left) + leaves(n.right)
        self.assertTrue(all(sum(l.counts.values()) >= 5 for l in leaves(t.root)))

    def test_min_samples_split_and_validation(self):
        self.assertTrue(DecisionTree(min_samples_split=100).fit(DEMO_X, DEMO_Y).root.is_leaf)
        for bad in ({"max_depth": -1}, {"min_samples_split": 1}, {"min_samples_leaf": 0}):
            with self.assertRaises(ValueError):
                DecisionTree(**bad)


if __name__ == "__main__":
    unittest.main()
