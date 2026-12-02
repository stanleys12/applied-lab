"""HNSW: a hierarchical navigable small-world graph (Malkov & Yashunin).

Every vector is a node. Each node gets a random top layer (exponentially
distributed); layer 0 holds all nodes, higher layers hold ever fewer. A search
descends greedily from the sparse top layer, then runs a best-first search with a
beam of `ef` candidates on layer 0. Neighbour lists are pruned with the paper's
diversity heuristic. Distance computations are counted so the cost is comparable
with the other indexes.
"""
import heapq
import math
import random


class HNSWIndex:
    def __init__(self, vectors, m=8, ef_construction=40, seed=0):
        if m < 2:
            raise ValueError("m must be at least 2")
        self.vectors = vectors
        self.m, self.m0 = m, 2 * m          # layer 0 allows twice as many links
        self.ef_construction = ef_construction
        self.level_mult = 1 / math.log(m)
        self.rng = random.Random(seed)
        self.links = []                      # links[node][layer] -> list of ids
        self.entry = None
        self.top = -1
        self.calls = 0
        for i in range(len(vectors)):
            self._insert(i)

    def _dist(self, query, i):
        self.calls += 1
        return math.dist(query, self.vectors[i])

    def _search_layer(self, query, entries, ef, layer):
        """Best-first search; return up to `ef` (dist, id) pairs, nearest first."""
        seen = {i for _, i in entries}
        frontier = list(entries)
        heapq.heapify(frontier)
        best = [(-d, i) for d, i in entries]   # max-heap of the current ef best
        heapq.heapify(best)
        while frontier:
            d, i = heapq.heappop(frontier)
            if len(best) >= ef and d > -best[0][0]:
                break
            for j in self.links[i][layer]:
                if j in seen:
                    continue
                seen.add(j)
                dj = self._dist(query, j)
                if len(best) < ef or dj < -best[0][0]:
                    heapq.heappush(frontier, (dj, j))
                    heapq.heappush(best, (-dj, j))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-nd, i) for nd, i in best)

    def _select(self, candidates, limit):
        """Diversity heuristic: keep a candidate only if it is closer to the base
        point than to every neighbour already kept, so links point in varied
        directions. Leftovers fill the list if it is not yet full."""
        kept, skipped = [], []
        for d, i in sorted(candidates):
            if len(kept) >= limit:
                break
            if all(d < math.dist(self.vectors[i], self.vectors[k]) for _, k in kept):
                kept.append((d, i))
            else:
                skipped.append((d, i))
        kept += skipped[:limit - len(kept)]
        return [i for _, i in kept]

    def _insert(self, i):
        level = int(-math.log(1 - self.rng.random()) * self.level_mult)
        self.links.append([[] for _ in range(level + 1)])
        if self.entry is None:
            self.entry, self.top = i, level
            return
        q = self.vectors[i]
        near = [(self._dist(q, self.entry), self.entry)]
        for layer in range(self.top, level, -1):
            near = self._search_layer(q, near, 1, layer)
        for layer in range(min(level, self.top), -1, -1):
            near = self._search_layer(q, near, self.ef_construction, layer)
            limit = self.m0 if layer == 0 else self.m
            mine = self._select(near, self.m)
            self.links[i][layer] = mine
            for j in mine:
                back = self.links[j][layer]
                back.append(i)
                if len(back) > limit:
                    vj = self.vectors[j]
                    self.links[j][layer] = self._select(
                        [(math.dist(vj, self.vectors[x]), x) for x in back], limit)
        if level > self.top:
            self.entry, self.top = i, level

    def search(self, query, k, ef=None):
        """Return (ids, distance_computations). `ef` (default k) is the beam width;
        larger values trade work for recall. It is raised to at least k."""
        ef = max(ef or k, k)
        before = self.calls
        near = [(self._dist(query, self.entry), self.entry)]
        for layer in range(self.top, 0, -1):
            near = self._search_layer(query, near, 1, layer)
        near = self._search_layer(query, near, ef, 0)
        return [i for _, i in near[:k]], self.calls - before
