import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ann
import bench
import compare


class CheapestTest(unittest.TestCase):
    def test_picks_first_setting_reaching_target(self):
        settings = [("bad", lambda q, k: ([9], 1, 0)),
                    ("good", lambda q, k: ([0], 5, 7)),
                    ("later", lambda q, k: ([0], 50, 0))]
        row = compare.cheapest(settings, ["q"], [[0]], 1, 0.9)
        self.assertEqual(row, ("good", 1.0, 5.0, 7.0))

    def test_unreached_target_is_none(self):
        settings = [("bad", lambda q, k: ([9], 1, 0))]
        self.assertIsNone(compare.cheapest(settings, ["q"], [[0]], 1, 0.5))


class MethodsTest(unittest.TestCase):
    def test_every_setting_runs_and_memory_includes_raw_vectors(self):
        base, queries = bench.make_data(300, 1, dim=8)
        names = []
        for name, size, settings in compare.methods(base, nlist=8, m=4, ksub=16):
            names.append(name)
            self.assertGreaterEqual(size, 4 * 8)
            for label, search in settings:
                ids, full, codes = search(queries[0], 5)
                self.assertLessEqual(len(ids), 5, (name, label))
                self.assertGreater(full, 0)
                self.assertGreaterEqual(codes, 0)
        self.assertEqual(names, ["exact", "ivf", "pq+rerank", "ivf-pq", "hnsw"])

    def test_exact_reaches_full_recall(self):
        base, queries = bench.make_data(300, 3, dim=8)
        _, _, settings = next(compare.methods(base))
        truth = [ann.ExactIndex(base).search(q, 5)[0] for q in queries]
        self.assertEqual(compare.cheapest(settings, queries, truth, 5, 1.0)[1], 1.0)


if __name__ == "__main__":
    unittest.main()
