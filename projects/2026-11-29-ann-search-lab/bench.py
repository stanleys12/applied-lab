"""Recall@k versus search cost on synthetic clustered data (`python3 bench.py`)."""
import random

import ann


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


if __name__ == "__main__":
    main()
