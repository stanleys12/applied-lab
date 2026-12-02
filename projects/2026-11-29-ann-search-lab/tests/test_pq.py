import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ann
import bench
import pq


class PQTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.queries = bench.make_data(600, 20)
        cls.index = pq.PQIndex(cls.base, m=4, ksub=32)

    def test_codes_are_m_bytes_within_codebook(self):
        for code in self.index.codes:
            self.assertEqual(len(code), 4)
            self.assertLess(max(code), 32)

    def test_adc_equals_distance_to_reconstruction(self):
        q = self.queries[0]
        table = self.index.pq.distance_table(q)
        for code in self.index.codes[:50]:
            expected = math.dist(q, self.index.pq.decode(code)) ** 2
            self.assertAlmostEqual(self.index.pq.adc(table, code), expected)

    def test_more_subquantizers_reduce_reconstruction_error(self):
        def error(m):
            quantizer = pq.ProductQuantizer(self.base, m, ksub=32)
            return sum(math.dist(v, quantizer.decode(quantizer.encode(v))) ** 2
                       for v in self.base)

        self.assertLess(error(8), error(2))

    def test_reranking_everything_is_exact(self):
        exact = ann.ExactIndex(self.base)
        for q in self.queries:
            ids, cost = self.index.search(q, 10, rerank=len(self.base))
            self.assertEqual((ids, cost), (exact.search(q, 10)[0], len(self.base)))

    def test_larger_shortlist_never_lowers_recall(self):
        exact = ann.ExactIndex(self.base)
        for q in self.queries:
            truth = exact.search(q, 10)[0]
            scores = [ann.recall(self.index.search(q, 10, rerank=r)[0], truth)
                      for r in (10, 30, 100)]
            self.assertEqual(scores, sorted(scores))

    def test_small_rerank_still_returns_k(self):
        ids, cost = self.index.search(self.queries[0], 10, rerank=3)
        self.assertEqual((len(ids), cost), (10, 10))

    def test_invalid_arguments(self):
        for kwargs in ({"m": 3}, {"m": 0}, {"m": 4, "ksub": 257}):
            with self.assertRaises(ValueError):
                pq.ProductQuantizer(self.base, **kwargs)
        with self.assertRaises(ValueError):
            self.index.search(self.queries[0], 10, rerank=-1)


class IVFPQTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.queries = bench.make_data(600, 20)
        cls.exact = ann.ExactIndex(cls.base)
        cls.index = pq.IVFPQIndex(cls.base, nlist=16, m=4, ksub=32)

    def test_all_cells_with_full_rerank_is_exact(self):
        for q in self.queries:
            ids, full, scanned = self.index.search(q, 10, nprobe=16, rerank=len(self.base))
            self.assertEqual(ids, self.exact.search(q, 10)[0])
            self.assertEqual(scanned, len(self.base))

    def test_probing_all_cells_matches_plain_pq_scan(self):
        flat = pq.PQIndex(self.base, m=4, ksub=32)  # same seed -> same codebooks
        for q in self.queries:
            self.assertEqual(self.index.search(q, 10, nprobe=16)[0], flat.search(q, 10)[0])

    def test_fewer_probes_scan_fewer_codes(self):
        q = self.queries[0]
        scanned = [self.index.search(q, 10, nprobe=p)[2] for p in (1, 4, 16)]
        self.assertEqual(scanned, sorted(scanned))
        self.assertLess(scanned[0], len(self.base))

    def test_cost_is_centroids_plus_reranked(self):
        _, full, _ = self.index.search(self.queries[0], 10, nprobe=4, rerank=30)
        self.assertEqual(full, 16 + 30)


if __name__ == "__main__":
    unittest.main()
