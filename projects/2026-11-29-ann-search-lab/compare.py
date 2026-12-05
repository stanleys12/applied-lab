"""All indexes side by side (`python3 compare.py [--target 0.95]`).

For each method, try its settings and report the cheapest one whose mean recall
reaches the target, with the work per query and the memory per vector.
"""
import argparse

import ann
import bench
import hnsw
import pq

FLOAT_BYTES = ID_BYTES = 4


def vector_bytes(vectors):
    """float32 storage for a list of equal-length vectors."""
    return FLOAT_BYTES * sum(len(v) for v in vectors)


def codebook_bytes(quantizer):
    return sum(vector_bytes(book) for book in quantizer.codebooks)


def methods(base, nlist=64, m=8, ksub=64):
    """Yield (name, bytes_per_vector, settings). `bytes_per_vector` counts all
    that must be stored, raw float32 vectors included when the search reads them.
    Each setting is (label, search) with search(q, k) -> (ids, full, codes)."""
    n = len(base)
    raw = FLOAT_BYTES * len(base[0])

    exact = ann.ExactIndex(base)
    yield "exact", raw, [("-", lambda q, k: (*exact.search(q, k), 0))]

    ivf = ann.IVFIndex(base, nlist)
    yield ("ivf", raw + ID_BYTES + vector_bytes(ivf.centroids) / n,
           [("nprobe=%d" % p, lambda q, k, p=p: (*ivf.search(q, k, p), 0))
            for p in (1, 2, 4, 8, 16, 32, nlist) if p <= nlist])

    flat = pq.PQIndex(base, m=m, ksub=ksub)
    yield ("pq+rerank", raw + m + codebook_bytes(flat.pq) / n,
           [("rerank=%d" % r, lambda q, k, r=r: (*flat.search(q, k, r), n))
            for r in (10, 20, 50, 100, 200)])

    both = pq.IVFPQIndex(base, nlist=nlist, m=m, ksub=ksub)
    shared = (codebook_bytes(both.pq) + vector_bytes(both.ivf.centroids)) / n
    yield ("ivf-pq", raw + m + ID_BYTES + shared,
           [("nprobe=%d" % p, lambda q, k, p=p: both.search(q, k, p, rerank=50))
            for p in (1, 2, 4, 8, 16, 32, nlist) if p <= nlist])

    graph = hnsw.HNSWIndex(base, m=8, ef_construction=60)
    links = sum(len(layer) for node in graph.links for layer in node)
    yield ("hnsw", raw + ID_BYTES * links / n,
           [("ef=%d" % ef, lambda q, k, ef=ef: (*graph.search(q, k, ef), 0))
            for ef in (10, 20, 40, 80, 160)])


def cheapest(settings, queries, truth, k, target):
    """First setting (they are ordered cheapest first) whose mean recall reaches
    `target`, as (label, recall, full_dists, codes_scanned); None if none does."""
    for label, search in settings:
        rec = full = codes = 0
        for q, t in zip(queries, truth):
            ids, f, c = search(q, k)
            rec += ann.recall(ids, t)
            full += f
            codes += c
        n = len(queries)
        if rec / n >= target:
            return label, rec / n, full / n, codes / n
    return None


def main(argv=None, n=4000, n_queries=100, k=10):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", type=float, default=0.95, help="recall@10 to reach")
    args = parser.parse_args(argv)
    if not 0 < args.target <= 1:
        parser.error("--target must be in (0, 1]")

    base, queries = bench.make_data(n, n_queries)
    exact = ann.ExactIndex(base)
    truth = [exact.search(q, k)[0] for q in queries]
    print("n=%d dim=%d queries=%d target recall@%d >= %.3f"
          % (n, len(base[0]), n_queries, k, args.target))
    print("%-10s %-11s %7s %11s %13s %9s"
          % ("method", "setting", "recall", "full dists", "codes scanned", "B/vector"))
    for name, size, settings in methods(base):
        row = cheapest(settings, queries, truth, k, args.target)
        if row is None:
            print("%-10s not reached by any setting tried" % name)
            continue
        print("%-10s %-11s %7.3f %11.0f %13.0f %9.1f" % (name, *row, size))


if __name__ == "__main__":
    main()
