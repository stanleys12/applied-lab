"""Approximate nearest-neighbour search from scratch (Euclidean distance).

ExactIndex is the ground truth. IVFIndex ("inverted file") clusters the data
with k-means and, per query, scans only the `nprobe` closest clusters.
"""
import heapq
import math
import random


def nearest(query, centroids):
    return min(range(len(centroids)), key=lambda i: math.dist(query, centroids[i]))


def mean(points):
    return tuple(sum(col) / len(points) for col in zip(*points))


def kmeans_pp(points, k, rng):
    """k-means++ seeding: pick each new centre with probability ~ squared distance."""
    centres = [rng.choice(points)]
    d2 = [math.dist(p, centres[0]) ** 2 for p in points]
    while len(centres) < k:
        # All-zero weights mean every point already coincides with a centre.
        c = rng.choices(points, weights=d2)[0] if any(d2) else rng.choice(points)
        centres.append(c)
        d2 = [min(old, math.dist(p, c) ** 2) for old, p in zip(d2, points)]
    return centres


def kmeans(points, k, rng, iters=15):
    """Lloyd's algorithm. Return `k` centroids."""
    if not 1 <= k <= len(points):
        raise ValueError("k must be between 1 and the number of points")
    centres = kmeans_pp(points, k, rng)
    for _ in range(iters):
        groups = [[] for _ in range(k)]
        for p in points:
            groups[nearest(p, centres)].append(p)
        # An empty cluster keeps its old centre instead of dividing by zero.
        updated = [mean(g) if g else c for g, c in zip(groups, centres)]
        if updated == centres:
            break
        centres = updated
    return centres


def top_k(query, vectors, ids, k):
    """The `k` ids closest to `query`; ties are broken by id."""
    return [i for _, i in heapq.nsmallest(k, ((math.dist(query, vectors[i]), i) for i in ids))]


class ExactIndex:
    def __init__(self, vectors):
        self.vectors = vectors

    def search(self, query, k):
        """Return (ids, number_of_distance_computations)."""
        n = len(self.vectors)
        return top_k(query, self.vectors, range(n), k), n


class IVFIndex:
    def __init__(self, vectors, nlist, seed=0):
        self.vectors = vectors
        self.centroids = kmeans(vectors, nlist, random.Random(seed))
        self.lists = [[] for _ in self.centroids]
        for i, v in enumerate(vectors):
            self.lists[nearest(v, self.centroids)].append(i)

    def candidates(self, query, nprobe):
        """Ids stored in the `nprobe` lists whose centroids are closest."""
        if nprobe < 1:
            raise ValueError("nprobe must be at least 1")
        probe = top_k(query, self.centroids, range(len(self.centroids)), nprobe)
        return [i for c in probe for i in self.lists[c]]

    def search(self, query, k, nprobe=1):
        """May return fewer than `k` ids if the probed lists are small. The cost
        counts centroid comparisons as well as candidate comparisons."""
        ids = self.candidates(query, nprobe)
        return top_k(query, self.vectors, ids, k), len(self.centroids) + len(ids)


def recall(found, truth):
    """Fraction of the true neighbours that were returned."""
    return len(set(found) & set(truth)) / len(truth)
