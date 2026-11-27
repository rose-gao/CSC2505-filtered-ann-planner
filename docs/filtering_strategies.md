# Search Strategy Implementation and Validation

## 1. Overview

This document describes the implementation and preliminary validation of two baseline filtered nearest-neighbor search strategies:

- Exact prefiltering using NumPy.
- Approximate postfiltering using FAISS HNSW.

Both strategies operate on the prepared SIFT dataset containing 10,000 database vectors and 100 query vectors of dimensionality 128. Searches use squared Euclidean distance and request the 10 nearest eligible neighbors.

## 2. Shared Strategy Interface

All search strategies implement the `SearchStrategy` abstract base class defined in `src/strategies/base.py`.

The interface provides two primary methods:

- `build(vectors)`: Initialize the strategy or construct its search index.
- `search(query, filter_mask, k)`: Execute a filtered nearest-neighbor search.

Searches return a `SearchResult` containing one-dimensional arrays of database vector IDs and corresponding squared L2 distances.

Returned IDs correspond to internal database row positions rather than original SIFT dataset IDs. Results contain at most k valid, unique, eligible vectors, ordered by ascending distance.

Incomplete results are permitted.

## 3. Exact Prefiltering

### 3.1. Implementation

Prefiltering is implemented in `src/strategies/prefilter.py` using NumPy.

For each query, the strategy:

1. Identifies eligible database IDs from the Boolean filter mask.
2. Extracts the corresponding database vectors.
3. Computes squared L2 distances between the query and all eligible vectors.
4. Performs stable sorting by distance.
5. Returns the first k eligible neighbors.

Stable sorting resolves equal-distance ties by ascending database row ID.

The strategy stores database vectors as contiguous float32 arrays. Distance calculations also use float32 arithmetic, whereas the offline ground truth uses float64 arithmetic.

Filtered vector subsets are not cached. Eligible IDs and vectors are extracted during each search.

### 3.2. Computational Complexity

Let N denote the number of database vectors, m the number of eligible vectors, and d the vector dimensionality.

The Boolean mask scan requires O(N) time. Extracting eligible vectors and computing their distances requires O(md) time. Full stable sorting requires O(m log m) time in the worst case.

The overall search complexity is therefore:

O(N + md + m log m).

Prefiltering performs exhaustive search over eligible vectors and is expected to achieve perfect recall, subject to numerical precision and distance tie-breaking.

## 4. HNSW Postfiltering

### 4.1. Implementation

Postfiltering is implemented in `src/strategies/postfilter.py` using FAISS `IndexHNSWFlat`.

A single global HNSW index is constructed over all database vectors. Vectors are inserted in their original database row order to preserve ID consistency.

For each query, the strategy:

1. Performs an unfiltered approximate nearest-neighbor search.
2. Retrieves a fixed number of candidate vectors.
3. Removes invalid candidate IDs, including FAISS missing-result sentinels.
4. Applies the Boolean filter mask to the retrieved candidate IDs.
5. Returns up to k eligible candidates in ascending distance order.

Metadata eligibility does not influence HNSW graph traversal.

The strategy does not perform adaptive retries, automatically increase the candidate count, or fall back to exact prefiltering when insufficient eligible candidates are retrieved.

### 4.2. Initial Parameters

| Parameter | Initial value |
|---|---:|
| Distance metric | Squared L2 |
| M | 32 |
| efConstruction | 200 |
| efSearch | 256 |
| Candidate count | 200 |
| Final result count | 10 |

These parameters are provisional and will be tuned during subsequent experiments.

Construction parameters require rebuilding the index when changed. Query-time parameters can be updated through `set_search_parameters()` without reconstructing the graph.

The `search_candidates()` method exposes unfiltered ANN retrieval for potential runtime local selectivity estimation.

### 4.3. Computational Characteristics

HNSW retrieval cost depends on graph structure, search breadth, candidate count, dimensionality, and dataset characteristics.

Candidate validation and metadata filtering require O(C) time, where C is the number of retrieved candidates.

Unlike exact prefiltering, postfiltering may return fewer than k eligible results or miss exact filtered nearest neighbors.

## 5. Evaluation Metrics

Evaluation functions are implemented in `src/metrics.py`.

### Recall@k

Recall is calculated as the number of retrieved IDs belonging to the exact filtered top-k ground truth divided by k.

The denominator remains fixed at k even when fewer results are returned. Duplicate IDs do not increase recall.

### Failure Indicator

A search is classified as incomplete when it returns fewer than k results.

Failure rate is the proportion of searches classified as incomplete. This is distinct from failing to achieve a target recall.

### Search Latency

Python search latency is measured using `time.perf_counter_ns()` and converted to milliseconds.

The timed region includes the strategy's search method and its internal operations.

Index construction, dataset loading, ground-truth computation, correctness validation, metric calculation, and result logging are excluded.

Preliminary measurements use precomputed Boolean masks and therefore do not include predicate-mask generation or planner overhead.

## 6. Testing and Correctness Validation

Unit tests are provided in:

- `tests/test_prefilter.py`
- `tests/test_postfilter.py`
- `tests/test_metrics.py`

The tests cover filtered retrieval correctness, database ID validity, metadata eligibility, distance calculations, distance ordering, incomplete results, empty filters, invalid inputs, HNSW parameter updates, recall calculation, failure detection, and latency conversion.

Real dataset validation is performed by `scripts/validate_strategies.py`.

Every measured search result is checked for:

- Valid and unique database IDs.
- Metadata eligibility.
- Matching ID and distance array lengths.
- Finite, nonnegative distances.
- Ascending distance ordering.
- At most k returned results.
- Agreement with independently recomputed float64 squared L2 distances.

Distance verification uses relative and absolute tolerances of 1e-5.

## 7. Preliminary Experimental Protocol

Preliminary validation uses only the 30 tuning queries from the saved query split. The 70 held-out evaluation queries are not searched.

Both strategies are evaluated under six filter conditions:

- Uncorrelated metadata at 5%, 25%, and 75% global selectivity.
- Correlated metadata at 5%, 25%, and 75% global selectivity.

Each strategy-filter configuration receives 10 untimed warmup searches followed by 30 measured searches.

This produces 120 warmup searches and 360 measured searches across 12 configurations.

FAISS is configured to use one thread. Index construction is performed once before the searches.

The validation experiment uses one measured execution per query-filter-strategy combination rather than the five repetitions planned for formal benchmarking.

## 8. Preliminary Validation Results

All 360 measured searches passed the result validity checks. Exact prefiltering achieved recall@10 of 1.0 on all 180 measured searches, with no incomplete results.

| Filter | Prefilter recall | Postfilter recall | Prefilter latency (ms) | Postfilter latency (ms) | Postfilter failure rate |
|---|---:|---:|---:|---:|---:|
| uncorr_005 | 1.0000 | 0.8667 | 0.1038 | 0.2695 | 0.5333 |
| uncorr_025 | 1.0000 | 1.0000 | 1.0251 | 0.2567 | 0.0000 |
| uncorr_075 | 1.0000 | 1.0000 | 3.0365 | 0.2586 | 0.0000 |
| corr_005 | 1.0000 | 0.3700 | 0.0964 | 0.2377 | 0.7667 |
| corr_025 | 1.0000 | 0.6333 | 0.9764 | 0.2516 | 0.4000 |
| corr_075 | 1.0000 | 0.9300 | 3.3283 | 0.2811 | 0.1000 |

Latency values represent mean search latency.

### 8.1. Preliminary Observations

Prefilter latency increases with global selectivity because more eligible vectors must be processed.

Postfilter latency remains comparatively stable across filter conditions when its search parameters and candidate count are fixed.

Correlated filters exhibit lower postfilter recall and higher failure rates than their uncorrelated counterparts at the same global selectivity.

Across all 180 postfilter searches, recall equals the number of returned results divided by 10. Thus, all returned neighbors belong to the exact filtered top-10 ground truth, and observed recall losses are associated with incomplete retrieval.

Postfilter returns zero results for 25 queries, all under correlated filters.

Exact local selectivity exhibits a positive association with postfilter recall in configurations where recall varies. This motivates investigating local selectivity as a feature for adaptive strategy selection.

## 9. Reproducing Validation

From the repository root, execute:

`python -m pytest tests/ -v`

`python -m scripts.validate_strategies`

The validation script reads the existing prepared dataset artifacts without regenerating them.

Results are saved to:

- `results/raw/strategy_validation.csv`
- `results/summaries/strategy_validation_summary.csv`

## 10. Limitations and Future Work

These measurements are preliminary tuning-set diagnostics rather than final experimental results.

The main limitations are:

- HNSW parameters have not yet been tuned.
- Only one measured execution is performed per query and configuration.
- Fixed execution order may introduce caching or execution-order effects.
- Predicate-mask generation and planner overhead are excluded.
- Numerical-library thread settings beyond FAISS have not been explicitly controlled.
- Latency comparisons are not necessarily performed at matched recall.
- Exact local selectivity is available only as an offline diagnostic and must not be used directly by the runtime planner.
- Held-out evaluation has not yet been performed.

Subsequent work will integrate ACORN, tune search parameters, perform repeated benchmarking, and evaluate adaptive strategy selection using the held-out query set.



## Building ACORN
Working build command--
```
cmake -S third_party/acorn \
      -B third_party/acorn/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=gcc \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_PREFIX_PATH=C:/msys64/ucrt64 \
      -DFAISS_ENABLE_GPU=OFF \
      -DFAISS_ENABLE_PYTHON=OFF \
      -DFAISS_OPT_LEVEL=generic \
      -DBUILD_TESTING=OFF \
      -DBUILD_SHARED_LIBS=OFF \
      -DBLA_VENDOR=OpenBLAS \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_SKIP_INSTALL_RULES=ON
```