import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ann
import bench
import hnsw


class HNSWTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.queries = bench.make_data(800, 30)
        cls.exact = ann.ExactIndex(cls.base)
        cls.truth = [cls.exact.search(q, 10)[0] for q in cls.queries]
        cls.index = hnsw.HNSWIndex(cls.base, m=8, ef_construction=40)

    def test_degree_limits_and_valid_ids(self):
        n = len(self.base)
        for node_links in self.index.links:
            for layer, lst in enumerate(node_links):
                self.assertLessEqual(len(lst), self.index.m0 if layer == 0 else self.index.m)
                self.assertTrue(all(0 <= j < n for j in lst))

    def test_wider_beam_gives_high_recall_with_less_work_than_exact(self):
        r, cost = bench.evaluate(lambda q, k: self.index.search(q, k, ef=100),
                                 self.queries, self.truth, 10)
        self.assertGreater(r, 0.95)
        self.assertLess(cost, len(self.base))

    def test_recall_does_not_drop_with_larger_ef(self):
        lo, _ = bench.evaluate(lambda q, k: self.index.search(q, k, ef=10),
                               self.queries, self.truth, 10)
        hi, _ = bench.evaluate(lambda q, k: self.index.search(q, k, ef=80),
                               self.queries, self.truth, 10)
        self.assertGreaterEqual(hi, lo)

    def test_tiny_indexes(self):
        one = hnsw.HNSWIndex([(0.0, 0.0)])
        self.assertEqual(one.search((1.0, 1.0), 3)[0], [0])
        with self.assertRaises(ValueError):
            hnsw.HNSWIndex([(0.0,)], m=1)


if __name__ == "__main__":
    unittest.main()
