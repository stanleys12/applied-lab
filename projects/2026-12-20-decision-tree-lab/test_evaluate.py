import unittest
from evaluate import (make_blobs, train_test_split, accuracy, confusion_matrix,
                      format_confusion, depth_sweep)


class EvaluateTests(unittest.TestCase):
    def test_split_is_disjoint_deterministic(self):
        X, y = make_blobs(10)
        a = train_test_split(X, y, 0.3, seed=1)
        b = train_test_split(X, y, 0.3, seed=1)
        self.assertEqual(a, b)
        self.assertEqual(len(a[0]) + len(a[2]), 30)
        self.assertEqual(len(a[2]), 9)
        self.assertEqual(len({tuple(r) for r in a[0]} & {tuple(r) for r in a[2]}), 0)

    def test_split_validation(self):
        for f in (0, 1, -0.1):
            with self.assertRaises(ValueError):
                train_test_split([[1]] * 4, [0] * 4, f)

    def test_accuracy(self):
        self.assertEqual(accuracy([1, 1, 0, 0], [1, 0, 0, 0]), 0.75)
        with self.assertRaises(ValueError):
            accuracy([], [])

    def test_confusion_matrix(self):
        labels, m = confusion_matrix(["a", "a", "b", "b"], ["a", "b", "b", "b"])
        self.assertEqual(labels, ["a", "b"])
        self.assertEqual(m, [[1, 1], [0, 2]])
        self.assertIn("predicted", format_confusion(labels, m))

    def test_deep_tree_overfits(self):
        X, y = make_blobs(60, seed=3)
        Xtr, ytr, Xte, yte = train_test_split(X, y, 0.3, seed=3)
        rows = dict((d, (tr, te)) for d, tr, te in depth_sweep(Xtr, ytr, Xte, yte, [2, None]))
        self.assertEqual(rows[None][0], 1.0)           # memorises training data
        self.assertLess(rows[None][1], rows[None][0])  # but generalises worse


if __name__ == "__main__":
    unittest.main()
