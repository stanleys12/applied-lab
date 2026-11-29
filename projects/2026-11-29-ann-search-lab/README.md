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

## Increments
1. Exact search, k-means++ / Lloyd, IVF index with `nprobe`, recall-vs-cost benchmark, tests (done)
