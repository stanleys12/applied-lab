# ann-search-lab

Approximate nearest-neighbour (ANN) search from scratch: the core of vector
databases, built with the stdlib only to see where the speed comes from and what
accuracy it costs.

## Vision
Exact search as ground truth -> IVF (k-means partitions) -> product quantization
(compressed vectors) -> HNSW (navigable small-world graph) -> one benchmark
comparing recall, search work and memory across them.

## Run
    python3 bench.py                         # recall@10 vs distance computations
    python3 -m unittest discover -s tests

`bench.py` uses synthetic data: base vectors and held-out queries drawn from the
same seeded Gaussian mixture. The results show how the algorithms behave on
clustered data like this, not on real embeddings. Cost is the number of distance
computations (including centroid comparisons), which does not depend on the
machine the way wall-clock time does. It excludes index build time.

## IVF in one paragraph
k-means splits the vectors into `nlist` cells. A query ranks the cell centroids
and scans only the `nprobe` closest cells. Neighbours that sit across a cell
boundary are missed at low `nprobe`; raising it buys recall with more work.
Probing every cell is exact search plus the centroid overhead.

## Product quantization
`pq.py` cuts each vector into `m` parts and replaces each part with the id of its
nearest codebook centroid, giving one byte per part. The query is not compressed:
a table of query-to-centroid distances lets each code be scored with `m` lookups
(ADC). On the default benchmark (16 dims, 64 centroids per codebook, seed 1):

| m (code bytes) | recall@10, ADC only | recall@10, re-rank 50 |
|---|---|---|
| 2 | 0.208 | 0.690 |
| 4 | 0.440 | 0.920 |
| 8 | 0.770 | 1.000 (rounded) |

A raw float32 vector is 64 bytes, and the codebooks add a fixed 4096 bytes.
Caveats: PQ here is still a linear scan over every code, so it saves memory and
full-precision arithmetic but does not prune the search. Pure Python wall-clock
time would not show the speed of real table-lookup kernels, so it isn't reported.
Re-ranking needs the raw vectors kept somewhere. The codebooks are trained on the
indexed vectors; the queries are held out.

## Increments
1. Exact search, k-means++ / Lloyd, IVF index with `nprobe`, recall-vs-cost benchmark, tests (done)
2. Product quantization: codebooks, byte codes, ADC scan, exact re-ranking, recall/memory table (done)
