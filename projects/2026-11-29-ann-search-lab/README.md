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
    python3 compare.py --target 0.95         # cheapest setting of every index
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

## IVF-PQ
`pq.IVFPQIndex` combines the two: IVF picks `nprobe` cells, and only their codes
are ADC-scanned, then 50 candidates are re-ranked exactly. This fixes plain PQ
scanning every code. Default benchmark (nlist=64, m=8, 64 centroids, seed 1):

| nprobe | recall@10 | full-precision dists | codes scanned |
|---|---|---|---|
| 1 | 0.777 | 111 | 75 |
| 2 | 0.936 | 114 | 136 |
| 4 | 0.980 | 114 | 267 |
| 8 | 0.995 | 114 | 539 |

Full-precision cost is 64 centroid comparisons plus 50 re-ranks; the code scans
are cheap table lookups counted separately. Codes encode raw vectors rather than
residuals from the cell centroid, so recall is limited by plain PQ error.

## HNSW
`hnsw.py` builds a layered proximity graph: each vector gets a random top layer,
upper layers are sparse "express lanes", and layer 0 holds everyone. A query
descends greedily, then runs a best-first search with a beam of `ef` candidates.
Links are chosen with the diversity heuristic and capped at `2m` on layer 0, `m`
above. Default benchmark (4000 vectors, m=8, ef_construction=60, seed 1), against
4000 for exact search:

| ef | recall@10 | distance computations/query |
|---|---|---|
| 10 | 0.918 | 132 |
| 20 | 0.984 | 177 |
| 40 | 0.997 | 245 |
| 80 | 1.000 (rounded) | 385 |

Caveats: build cost is excluded and is far higher than for IVF; the graph is held
as Python lists, so its memory is not comparable with the PQ byte figures; the
data is a low-dimensional (16) Gaussian mixture, which is easy for graph search.

## Side by side
`compare.py` takes the cheapest tried setting of each index that reaches a recall
target (default benchmark, target 0.95):

| method | setting | recall@10 | full-precision dists | codes scanned | bytes/vector |
|---|---|---|---|---|---|
| exact | - | 1.000 | 4000 | 0 | 64.0 |
| ivf | nprobe=4 | 0.980 | 331 | 0 | 69.0 |
| pq+rerank | rerank=20 | 0.964 | 20 | 4000 | 73.0 |
| ivf-pq | nprobe=4 | 0.980 | 114 | 267 | 78.0 |
| hnsw | ef=20 | 0.984 | 177 | 0 | 119.5 |

Bytes count float32 vectors, 4-byte ids and links, codes, codebooks and
centroids, not Python object overhead. Every method here keeps the raw vectors,
so PQ adds memory; it only saves memory if you drop re-ranking and accept lower
recall. Settings are a coarse grid, so recall overshoots the target by different
amounts, and they are chosen on the same queries that are reported. Full-precision
distances and code lookups cost different amounts, so no single winner is named.

## Increments
1. Exact search, k-means++ / Lloyd, IVF index with `nprobe`, recall-vs-cost benchmark, tests (done)
2. Product quantization: codebooks, byte codes, ADC scan, exact re-ranking, recall/memory table (done)
3. HNSW: layered graph, diversity-heuristic link pruning, `ef` beam search, tests, benchmark table (done)
4. IVF-PQ: cell pruning combined with ADC code scans and exact re-ranking (done)
5. Side-by-side comparison at a target recall, with memory per vector (done)
