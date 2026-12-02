"""Recall@k versus search cost on synthetic clustered data (`python3 bench.py`)."""
import random

import ann
import hnsw
import pq


def make_data(n, queries, dim=16, clusters=40, spread=0.7, seed=1):
    """Draw base vectors and held-out queries from one Gaussian mixture."""
    rng = random.Random(seed)
    centres = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(clusters)]

    def draw():
        c = rng.choice(centres)
        return tuple(x + rng.gauss(0, spread) for x in c)

    return [draw() for _ in range(n)], [draw() for _ in range(queries)]


def evaluate(search, queries, truth, k):
    """Return (mean recall, mean distance computations) for `search(query, k)`."""
    total_recall = total_cost = 0
    for q, t in zip(queries, truth):
        ids, cost = search(q, k)
        total_recall += ann.recall(ids, t)
        total_cost += cost
    return total_recall / len(queries), total_cost / len(queries)


def main(n=4000, n_queries=100, k=10):
    base, queries = make_data(n, n_queries)
    exact = ann.ExactIndex(base)
    truth = [exact.search(q, k)[0] for q in queries]
    ivf = ann.IVFIndex(base, nlist=64)
    print("n=%d dim=%d queries=%d" % (n, len(base[0]), n_queries))
    print("%-12s %9s %14s" % ("index", "recall@%d" % k, "dists/query"))
    print("%-12s %9.3f %14.0f" % ("exact", 1.0, n))
    for nprobe in (1, 2, 4, 8, 16):
        r, cost = evaluate(lambda q, k: ivf.search(q, k, nprobe), queries, truth, k)
        print("%-12s %9.3f %14.0f" % ("ivf p=%d" % nprobe, r, cost))
    bench_pq(base, queries, truth, k)
    bench_hnsw(base, queries, truth, k)
    bench_ivfpq(base, queries, truth, k)


def bench_ivfpq(base, queries, truth, k):
    index = pq.IVFPQIndex(base, nlist=64, m=8, ksub=64)
    print("\nIVF-PQ nlist=64 m=8 rerank=50: probe fewer cells, scan fewer codes")
    print("%-12s %9s %14s %14s" % ("index", "recall@%d" % k, "full dists", "codes scanned"))
    for nprobe in (1, 2, 4, 8):
        total = scanned = rec = 0
        for q, t in zip(queries, truth):
            ids, full, n_codes = index.search(q, k, nprobe, rerank=50)
            rec += ann.recall(ids, t)
            total += full
            scanned += n_codes
        n = len(queries)
        print("%-12s %9.3f %14.0f %14.0f" % ("p=%d" % nprobe, rec / n, total / n, scanned / n))


def bench_hnsw(base, queries, truth, k):
    index = hnsw.HNSWIndex(base, m=8, ef_construction=60)
    print("\nHNSW m=8 ef_construction=60 (top layer %d, build cost excluded)" % index.top)
    print("%-12s %9s %14s" % ("index", "recall@%d" % k, "dists/query"))
    for ef in (10, 20, 40, 80):
        r, cost = evaluate(lambda q, k: index.search(q, k, ef), queries, truth, k)
        print("%-12s %9.3f %14.0f" % ("hnsw ef=%d" % ef, r, cost))


def bench_pq(base, queries, truth, k):
    # Memory counts float32 vectors (4 bytes per value), the usual storage format,
    # although Python's own float objects are much larger.
    raw = 4 * len(base[0])
    print("\nPQ: every query also scores all %d codes by table lookup" % len(base))
    print("%-18s %9s %14s %11s %14s" % ("index", "recall@%d" % k, "full dists",
                                        "code B/vec", "codebook B"))
    for m in (2, 4, 8):
        index = pq.PQIndex(base, m=m, ksub=64)
        book_bytes = 4 * sum(len(c) for book in index.pq.codebooks for c in book)
        for rerank in (0, 50):
            r, cost = evaluate(lambda q, k: index.search(q, k, rerank), queries, truth, k)
            label = "pq m=%d%s" % (m, " rerank=%d" % rerank if rerank else "")
            print("%-18s %9.3f %14.0f %11d %14d" % (label, r, cost, m, book_bytes))
    print("raw float32 vectors: %d B/vec (re-ranking must keep these too)" % raw)


if __name__ == "__main__":
    main()
