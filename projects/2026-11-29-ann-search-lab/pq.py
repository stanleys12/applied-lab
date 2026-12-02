"""Product quantization (PQ): store each vector as `m` one-byte codes.

A vector is cut into `m` equal sub-vectors, and k-means learns a codebook of up
to 256 centroids for each position. A query stays uncompressed: we precompute its
squared distance to every codebook entry, then score each stored code with `m`
table lookups (asymmetric distance computation, ADC).
"""
import heapq
import math
import random

import ann


class ProductQuantizer:
    def __init__(self, train, m, ksub=256, seed=0, iters=15):
        dim = len(train[0])
        if m < 1 or dim % m:
            raise ValueError("m must be positive and divide the dimension (%d)" % dim)
        if not 1 <= ksub <= 256:
            raise ValueError("ksub must be in 1..256 so a code fits in a byte")
        self.m, self.width = m, dim // m
        rng = random.Random(seed)
        self.codebooks = [ann.kmeans([self._part(v, j) for v in train], ksub, rng, iters)
                          for j in range(m)]

    def _part(self, vector, j):
        return vector[j * self.width:(j + 1) * self.width]

    def encode(self, vector):
        return bytes(ann.nearest(self._part(vector, j), book)
                     for j, book in enumerate(self.codebooks))

    def decode(self, code):
        """The lossy reconstruction: concatenated codebook entries."""
        return tuple(x for book, c in zip(self.codebooks, code) for x in book[c])

    def distance_table(self, query):
        """table[j][c] = squared distance from query part j to codebook entry c."""
        return [[math.dist(self._part(query, j), entry) ** 2 for entry in book]
                for j, book in enumerate(self.codebooks)]

    @staticmethod
    def adc(table, code):
        """Squared distance between the query and decode(code)."""
        return sum(row[c] for row, c in zip(table, code))


class PQIndex:
    """Linear scan over PQ codes, optionally re-ranking a shortlist exactly.

    Re-ranking needs the original vectors. In a real system they could live on
    slower storage, but they are not free, so memory figures list them apart.
    """

    def __init__(self, vectors, m, ksub=256, seed=0):
        self.vectors = vectors
        self.pq = ProductQuantizer(vectors, m, ksub, seed)
        self.codes = [self.pq.encode(v) for v in vectors]

    def search(self, query, k, rerank=0):
        """Return (ids, full_precision_distance_computations).

        With rerank=0 the ids are ordered by ADC alone. Otherwise the best
        max(rerank, k) ADC candidates are re-sorted by true distance. Either way
        every code is scored, which costs table lookups not counted in the cost.
        """
        if rerank < 0:
            raise ValueError("rerank cannot be negative")
        table = self.pq.distance_table(query)
        shortlist = max(rerank, k) if rerank else k
        ids = [i for _, i in heapq.nsmallest(
            shortlist, ((self.pq.adc(table, c), i) for i, c in enumerate(self.codes)))]
        if not rerank:
            return ids, 0
        return ann.top_k(query, self.vectors, ids, k), len(ids)


class IVFPQIndex:
    """IVF pruning plus PQ compression: probe `nprobe` cells, ADC-scan only their
    codes, optionally re-rank a shortlist exactly. This removes the plain PQIndex
    caveat that every code is scanned. Codes encode the raw vectors (not residuals
    from the cell centroid), so one shared distance table serves all cells."""

    def __init__(self, vectors, nlist, m, ksub=256, seed=0):
        self.vectors = vectors
        self.ivf = ann.IVFIndex(vectors, nlist, seed)
        self.pq = ProductQuantizer(vectors, m, ksub, seed)
        self.codes = [self.pq.encode(v) for v in vectors]

    def search(self, query, k, nprobe=1, rerank=0):
        """Return (ids, full_precision_distance_computations, codes_scanned).
        Full-precision cost = centroid comparisons + re-ranked vectors."""
        if rerank < 0:
            raise ValueError("rerank cannot be negative")
        cands = self.ivf.candidates(query, nprobe)
        table = self.pq.distance_table(query)
        shortlist = max(rerank, k) if rerank else k
        ids = [i for _, i in heapq.nsmallest(
            shortlist, ((self.pq.adc(table, self.codes[i]), i) for i in cands))]
        full = len(self.ivf.centroids)
        if rerank:
            full += len(ids)
            ids = ann.top_k(query, self.vectors, ids, k)
        return ids, full, len(cands)
