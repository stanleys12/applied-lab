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


if __name__ == "__main__":
    unittest.main()
