import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ann
import bench


class IVFTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.queries = bench.make_data(600, 20)
        cls.exact = ann.ExactIndex(cls.base)
        cls.ivf = ann.IVFIndex(cls.base, nlist=16)

    def test_every_vector_is_in_exactly_one_list(self):
        ids = sorted(i for lst in self.ivf.lists for i in lst)
        self.assertEqual(ids, list(range(len(self.base))))

    def test_probing_all_lists_matches_exact_search(self):
        for q in self.queries:
            self.assertEqual(self.ivf.search(q, 10, nprobe=16)[0],
                             self.exact.search(q, 10)[0])

    def test_more_probes_never_lower_recall_or_cost(self):
        for q in self.queries:
            truth = self.exact.search(q, 10)[0]
            runs = [self.ivf.search(q, 10, p) for p in (1, 2, 4, 8)]
            scores = [(ann.recall(ids, truth), cost) for ids, cost in runs]
            self.assertEqual(scores, sorted(scores))

    def test_kmeans_survives_duplicate_points(self):
        points = [(1.0, 1.0)] * 5
        self.assertEqual(ann.kmeans(points, 3, random.Random(0)), [(1.0, 1.0)] * 3)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            ann.kmeans([(0.0,)], 2, random.Random(0))
        with self.assertRaises(ValueError):
            self.ivf.search(self.queries[0], 5, nprobe=0)


if __name__ == "__main__":
    unittest.main()
