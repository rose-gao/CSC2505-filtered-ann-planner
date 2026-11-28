# Search Strategy Implementation and Validation

## 1. Overview

This document describes the implementation and preliminary validation of three baseline filtered nearest-neighbor search strategies:

- Exact prefiltering using NumPy.
- Approximate postfiltering using FAISS HNSW.
- Approximate filtered graph traversal using ACORN.

All three strategies operate on the prepared SIFT dataset containing 10,000 database vectors and 100 query vectors of dimensionality 128. Searches use squared Euclidean distance and request the 10 nearest eligible neighbors.

## 2. Shared Strategy Interface

Prefiltering and postfiltering implement the `SearchStrategy` abstract base class defined in `src/strategies/base.py`.

The interface provides two primary methods:

- `build(vectors)`: Initialize the strategy or construct its search index.
- `search(query, filter_mask, k)`: Execute a filtered nearest-neighbor search.

Searches return a `SearchResult` containing one-dimensional arrays of database vector IDs and corresponding squared L2 distances.

Returned IDs correspond to internal database row positions rather than original SIFT dataset IDs. Results contain at most k valid, unique, eligible vectors, ordered by ascending distance.

Incomplete results are permitted. ACORN uses a separate batched interface with the same `SearchResult` format (Section 12).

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

These are the initial parameters used for preliminary validation. Final tuned parameters are frozen in `configs/tuned_parameters.yaml`.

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

Real dataset validation is performed by `tests/validate_strategies.py`.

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

The two Python baselines are evaluated under six filter conditions:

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

`python -m tests.validate_strategies`

The validation script reads the existing prepared dataset artifacts without regenerating them.

Results are saved to:

- `results/raw/strategy_validation.csv`
- `results/summaries/validation/strategy_validation_summary.csv`

## 10. Limitations and Future Work

These measurements are preliminary tuning-set diagnostics rather than final experimental results.

The main limitations are:

- HNSW parameters were untuned during these preliminary measurements.
- Only one measured execution is performed per query and configuration.
- Fixed execution order may introduce caching or execution-order effects.
- Predicate-mask generation and planner overhead are excluded.
- Numerical-library thread settings beyond FAISS have not been explicitly controlled.
- Latency comparisons are not necessarily performed at matched recall.
- Exact local selectivity is available only as an offline diagnostic and must not be used directly by the runtime planner.
- Held-out queries were not searched during preliminary validation.

ACORN integration and validation are described below. Parameter tuning and repeated held-out benchmarking have since been completed; see `experimental_benchmarking.md`. Adaptive planner evaluation remains pending.

## 11. ACORN: Native Windows Build

### 11.1. Source and environment

ACORN performs approximate nearest-neighbor search with the filter applied during graph traversal, rather than filtering a fixed list of unfiltered candidates afterward. The implementation is based on the upstream repository https://github.com/guestrin-lab/ACORN, commit `c259f11cdbec880671658eaa0d8747e2cc9de79d`, vendored in `third_party/acorn/`. Use the project's patched source rather than replacing it with a fresh upstream clone. Retain upstream license notices.

The library was built natively on 64-bit Windows using MSYS2 UCRT64, GCC 16.2.0, Ninja, CMake, OpenMP and OpenBLAS. WSL, Ubuntu and a separate Python installation are not required. The existing Python virtual environment is used for experiments.

### 11.2. Install the toolchain

Install MSYS2 from https://www.msys2.org/ (the commands below assume `C:\msys64`). Open the **UCRT64** terminal, not the plain MSYS terminal. Update packages with `pacman -Syu`; restart the terminal and repeat if requested by the updater. Then install:

```bash
pacman -S --needed \
    mingw-w64-ucrt-x86_64-gcc \
    mingw-w64-ucrt-x86_64-cmake \
    mingw-w64-ucrt-x86_64-ninja \
    mingw-w64-ucrt-x86_64-openblas \
    mingw-w64-ucrt-x86_64-zlib \
    mingw-w64-ucrt-x86_64-pkgconf \
    git
```

Navigate to the project repository root using the MSYS2 path syntax (`/c/Users/...`). Check that `echo $MSYSTEM` reports `UCRT64`, and that `g++ --version`, `cmake --version`, `ninja --version` and `pkg-config --modversion openblas` work.

### 11.3. Configure and compile

Run the following from the repository root in UCRT64. The first configuration may require internet access to fetch the JSON dependency.

```bash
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

bash scripts/build_acorn.sh
```

The build script first runs `cmake --build third_party/acorn/build --target faiss --parallel 4`, producing `third_party/acorn/build/faiss/libfaiss.a`. It then links the benchmark using:

```bash
g++ -std=c++11 -O3 -DNDEBUG -fopenmp \
    -Ithird_party/acorn \
    cpp/acorn_benchmark.cpp \
    third_party/acorn/build/faiss/libfaiss.a \
    -L/ucrt64/lib -lopenblas -lz \
    -o third_party/acorn/build/acorn_benchmark.exe
```

The CMake options disable GPU support, upstream Python bindings, upstream tests and installation rules, and select a generic CPU Release build with a static FAISS library. The policy-minimum option resolves compatibility with an older dependency's CMake configuration; skipping installation rules avoids an export/include-path configuration error. MKL was not required. The successful build emitted nonfatal C++ standard-extension and OpenMP deprecation warnings.

Ninja retains previously compiled objects, so rebuilding after a source correction is incremental. Recompile after changing native source, not after changing search parameters or datasets. Keep the generated build directory out of version control. A static FAISS archive does not mean the executable is fully self-contained: it still needs compatible runtime DLLs. The Python adapter adds `C:/msys64/ucrt64/bin` to the child process PATH. Adjust the configuration and build paths if MSYS2 is installed elsewhere. A standalone DLL bundle has not been validated on a clean machine.

### 11.4. Source adaptations

The following changes were needed or identified during integration. Paths are relative to `third_party/acorn/`.

| File | Change and reason |
|---|---|
| `faiss/impl/platform_macros.h` | Extend aligned allocation compatibility to MinGW on Windows. Include `<malloc.h>` and `<cerrno>` under `_WIN32`; use `_aligned_malloc` through the existing `posix_memalign` compatibility macro and pair it with `_aligned_free`. Preserve the POSIX allocation/free path elsewhere. This resolves the missing `posix_memalign` compilation error and avoids mismatched allocation and deallocation. |
| `faiss/utils/distances_simd.cpp` | Include `<cstdint>` and replace pointer-to-`long` casts in alignment checks in `fvec_madd` and `fvec_madd_and_argmin` with `reinterpret_cast<std::uintptr_t>(...)`. Windows uses 32-bit `long` even on 64-bit systems; the original casts could lose pointer bits. The alignment test and distance arithmetic are otherwise unchanged. |
| `faiss/impl/ACORN.cpp` | Allocate `ep_per_level` with `max_level + 1` entries, since the maximum level is used as an array index. In two neighbor traversal locations, check `nodeId < 0` before reading `hnsw.metadata[nodeId]`. These correct out-of-bounds accesses independently of Windows. |
| `faiss/impl/ACORN.cpp` | Initial candidate eligibility in `hybrid_search_from_candidates` was identified as a possible filter enforcement defect. The proposed correction is to require `filter_map[v1] && (!sel || sel->is_member(v1))` before adding the initial candidate to the result heap, without preventing traversal through that candidate. Empty-filter regression tests subsequently passed. Confirm whether this patch was actually applied in the committed source before describing it as an implemented modification in the paper. |

The first two changes are portability fixes; the remaining items concern correctness of the upstream implementation. Record the actual project commit used for final experiments and inspect its diff against upstream. The local patched source and exact toolchain versions should be retained for reproducibility.

## 12. ACORN Implementation and Scripts

### 12.1. Native benchmark

`cpp/acorn_benchmark.cpp` is the native executable entry point. It loads database vectors, integer metadata, query vectors and Boolean filter masks; constructs `faiss::IndexACORNFlat` using squared L2 distance; runs warmups and measured searches; validates returned IDs and distances; and writes a CSV. It builds one graph per invocation and reuses it for every case and repetition in that invocation. Metadata remains alive throughout the graph's lifetime.

The command-line interface accepts these positional arguments in order:

```text
vectors_path metadata_path queries_path masks_path output_path
N d Q k M gamma M_beta ef_search warmup_queries repetitions
```

Inputs are raw little-endian binary arrays in row-major order: vectors `(N,d)` and queries `(Q,d)` as float32, metadata `(N,)` as int32, and masks `(Q,N)` as one byte per entry (0 or 1). Q counts query/filter cases, not necessarily distinct queries. The executable uses one OpenMP thread. It measures each individual `index.search()` call with `std::chrono::steady_clock`, in milliseconds. Index construction, input loading, validation and CSV writing are outside the timed region. Warmups are not recorded; measured searches run in repetition-major order.

The native CSV contains `case_id`, `repetition`, `latency_ms`, `num_results`, followed by `id_0` through `id_{k-1}` and `distance_0` through `distance_{k-1}`. Missing neighbors are represented by trailing ID `-1` and distance `nan`.

### 12.2. Python adapter and configuration

`src/strategies/acorn.py` implements `ACORNStrategy`. It is deliberately not a subclass of `SearchStrategy`: the current executable cannot efficiently maintain an index across individual Python calls.

- The constructor receives one metadata realization and the graph/search parameters.
- `build(vectors)` validates and copies the database; it does not construct the native graph.
- `search_batch(queries, filter_masks, k, warmup_queries, repetitions)` writes temporary binary files, launches the executable once, validates its CSV and removes the temporary workspace.
- Each `TimedSearchResult` contains the case ID, repetition, native latency and a shared `SearchResult` with valid IDs and distances. Missing-result sentinels are removed; invalid or ineligible results cause an error rather than being silently discarded.
- `set_search_parameters(ef_search)` changes the next invocation's search breadth. Unlike HNSW's Python interface, a new invocation still rebuilds the graph.

The adapter checks subprocess exit status, timeout, output schema, complete case/repetition coverage, IDs, eligibility, distances and result counts. It sets OpenMP and OpenBLAS thread counts to one. Do not use Python's `timed_search()` to measure this batch adapter: that would include process startup and index construction.

Add the following under `strategy_parameters` in `configs/experiment.yaml` (already present in the integrated project):

```yaml
  acorn:
    M: 32
    gamma: 12
    M_beta: 32
    ef_search: 256
    executable: third_party/acorn/build/acorn_benchmark.exe
    runtime_bin_dir: C:/msys64/ucrt64/bin
    timeout_seconds: 600
```

`M` controls graph connectivity, `gamma` controls graph expansion, `M_beta` controls neighbor pruning, and `ef_search` controls search breadth. The upstream implementation sets `efConstruction = M * gamma` (384 here). These are initial, untuned parameters. ACORN-1 uses `gamma=1`; it was tested separately on synthetic data, not used for the SIFT validation reported below.

### 12.3. File responsibilities

| File | Responsibility |
|---|---|
| `third_party/acorn/` | Vendored and patched native library source. |
| `cpp/acorn_benchmark.cpp` | Native index construction, filtered search, timing and CSV output. |
| `scripts/build_acorn.sh` | Incremental library build and executable linking in UCRT64; assumes CMake configuration exists. |
| `src/strategies/acorn.py` | Python batch adapter, input serialization, subprocess handling and result parsing. |
| `configs/experiment.yaml` | Initial parameters, executable/runtime paths and timeout. |
| `tests/validate_acorn_executable.py` | Direct executable validation using synthetic binary inputs. |
| `tests/validate_acorn_adapter.py` | End-to-end synthetic validation through the Python adapter. |
| `tests/test_acorn.py` | Pytest correctness, parser, failure-handling and native integration tests. |
| `tests/validate_acorn_strategy.py` | SIFT tuning-set validation and ACORN metrics. |
| `tests/compare_strategy_validation.py` | Check workload agreement and combine ACORN and baseline results. |
| `tests/validate_strategies.py` | Preliminary baseline validation. |
| `src/validation.py` | Shared `load_npz()`, `validate_result()` and `summarize_results()` utilities. |

## 13. ACORN Correctness Validation

Validation was performed in stages before using the experimental dataset.

1. **Native smoke test:** A 100-vector, four-dimensional database with vector i equal to `(i,0,0,0)` and a zero query. Unfiltered top-5 IDs were `0,1,2,3,4`; the odd-ID filter returned `1,3,5,7,9`. Squared distances matched the squares of the IDs. Smoke tests passed before and after the graph memory-safety corrections.
2. **Executable validation:** The same synthetic database, with M=16, gamma=4, M_beta=16, efSearch=100 and k=5, was used for four cases, ten total warmups and five measured repetitions per case. All 20 searches passed exact ID/distance, record coverage and latency checks.
3. **Adapter validation:** Repeated the four cases through `ACORNStrategy.search_batch()`. All 20 results passed, including correct Python array types and removal of missing-result sentinels.
4. **Formal tests:** Covered invalid graph parameters, metadata, database and query shapes, masks, parameter updates, malformed CSV records, duplicate or ineligible IDs, missing results, subprocess errors/timeouts, distinct query vectors and ACORN-1. The user reported that the ACORN tests and existing project suite passed. Exact pytest totals were not recorded here; native tests are skipped when the executable is absent, so check the skip count when reproducing.

| Synthetic filter | Expected IDs | Results per search | Mean native latency (ms) |
|---|---|---:|---:|
| All eligible | 0, 1, 2, 3, 4 | 5 | 0.03168 |
| Odd IDs | 1, 3, 5, 7, 9 | 5 | 0.03020 |
| Empty | None | 0 | 0.01030 |
| Only IDs 1 and 3 | 1, 3 | 2 | 0.01046 |

The synthetic executable run reported 1.5411 ms for index addition/graph construction. These timings are functional diagnostics, not paper performance results. Exact retrieval on this small synthetic dataset does not guarantee exact retrieval on SIFT.

## 14. Preliminary SIFT Validation

### 14.1. Protocol

ACORN uses the same 10,000 SIFT vectors, 128 dimensions, squared L2 metric, k=10, six filters and 30 tuning queries as the Python baselines. The saved metadata arrays and masks are checked for consistency. Global selectivities of 5%, 25% and 75% correspond to 500, 2,500 and 7,500 eligible vectors. The 70 held-out queries are not searched.

One native batch is executed per filter configuration, using the corresponding correlated or uncorrelated metadata. Each batch constructs a graph, warms up on the first ten tuning queries, and measures all 30 tuning queries once. This produces six graph constructions, 60 warmup searches and 180 measured searches. Rebuilding per filter simplifies the warmup protocol; construction is excluded from search latency. The baseline warmups were performed before their measured searches, so warmup placement is not identical across implementations.

Every measured result passed the shared independent validity checks in Section 6, including float64 squared L2 recomputation with relative and absolute tolerances of 1e-5. All 180 cases were covered, with no duplicate records or held-out queries searched. The combined comparison contains 540 measured searches across 18 strategy/filter configurations.

### 14.2. ACORN results

| Filter | Mean recall | Min recall | Mean latency (ms) | P95 latency (ms) | Failure rate | Mean results | Meets 0.95 target |
|---|---:|---:|---:|---:|---:|---:|---|
| corr_005 | 0.5200 | 0.0000 | 0.2887 | 0.3041 | 0.0000 | 10.0 | No |
| corr_025 | 1.0000 | 1.0000 | 0.2935 | 0.3414 | 0.0000 | 10.0 | Yes |
| corr_075 | 1.0000 | 1.0000 | 0.2526 | 0.3128 | 0.0000 | 10.0 | Yes |
| uncorr_005 | 1.0000 | 1.0000 | 0.3848 | 0.3979 | 0.0000 | 10.0 | Yes |
| uncorr_025 | 1.0000 | 1.0000 | 0.4108 | 0.4462 | 0.0000 | 10.0 | Yes |
| uncorr_075 | 1.0000 | 1.0000 | 0.2648 | 0.2849 | 0.0000 | 10.0 | Yes |

ACORN achieved perfect recall on all 30 queries in five of six configurations. All 180 searches returned ten eligible vectors, so its incomplete-result rate was zero. Postfiltering had 54 incomplete searches out of 180 (30%); prefiltering had none. The mean recall target was met in six configurations by prefiltering, two by postfiltering and five by ACORN.

### 14.3. Restrictive correlated filter

The main exception was `corr_005`, where ACORN achieved mean recall 0.52 despite returning ten eligible results for every query. The raw CSV shows 15 queries with perfect recall, 12 with zero recall, two with recall 0.1 and one with recall 0.4. This is a retrieval-quality issue rather than an incomplete-result or eligibility failure.

Mean exact local selectivity for this configuration was 4.27%; its Pearson correlation with ACORN recall was approximately +0.151 (weak positive association, n=30). Exact local selectivity measures eligibility among the 100 exact unfiltered nearest neighbors. These observations suggest that local selectivity alone may not explain retrieval quality. Restricted graph reachability or traversal into a suboptimal region is a possible explanation, not an established cause. Subsequent tuning explored search breadth and graph parameters. Under the selected common graph configuration, mean recall remained 0.52 on tuning queries and reached 0.58 on held-out queries; the underlying cause remains unverified.

### 14.4. Comparison and planner implications

The following table illustrates the fastest strategy meeting mean recall >= 0.95 on the preliminary tuning measurements. It is not a trained planner or a held-out evaluation.

| Filter | Selected strategy | Mean recall | Mean latency (ms) |
|---|---|---:|---:|
| corr_005 | Prefilter | 1.00 | 0.0964 |
| corr_025 | ACORN | 1.00 | 0.2935 |
| corr_075 | ACORN | 1.00 | 0.2526 |
| uncorr_005 | Prefilter | 1.00 | 0.1038 |
| uncorr_025 | Postfilter | 1.00 | 0.2567 |
| uncorr_075 | Postfilter | 1.00 | 0.2586 |

At 5% selectivity, exact prefiltering is fast because only 500 vectors are eligible. At higher selectivities, approximate graph search becomes more attractive. ACORN improves correlated 25% recall from 0.6333 to 1.0 and is about 3.33 times faster than prefiltering in that condition. At correlated 75%, it achieves perfect recall with approximately 13.18 times lower mean latency than prefiltering (prefilter latency divided by ACORN latency). These are preliminary ratios, not final speedup claims.

Each strategy is selected in two configurations under the illustrative rule. This motivates adaptive selection, but the small difference between ACORN and postfiltering at uncorrelated 75% is not enough to establish a reliable winner. Subsequent tuning and held-out evaluation changed these choices; see `experimental_benchmarking.md`.

## 15. Reproduce ACORN Validation and Locate Results

After building in UCRT64, return to the normal Windows PowerShell terminal, activate the project's Python virtual environment and install its requirements if needed. Run from the repository root. The prepared artifacts must already exist in `data/processed/`; if absent, obtain the original SIFT files and follow the dataset preparation documentation before running `python -m scripts.prepare_data`. Use the saved query split and metadata rather than creating a new split for each strategy.

```powershell
python -m tests.validate_acorn_executable
python -m tests.validate_acorn_adapter
python -m pytest tests/test_acorn.py -v
python -m pytest tests/ -q
python -m tests.validate_strategies
python -m tests.validate_acorn_strategy
python -m tests.compare_strategy_validation
```

The last three commands regenerate the preliminary baseline, ACORN and combined measurements. If the original baseline CSVs are already present, the baseline command can be omitted to reproduce the original comparison. Preserve existing CSVs before rerunning if the original measurements are needed. Expect 180 ACORN measured searches, six ACORN configurations, 540 combined measured searches and 18 combined configurations. Latencies will vary across runs and machines. The comparison script currently assumes the default `results/raw/` and `results/summaries/validation/` directories.

### 15.1. CSV outputs

| Path | Contents and purpose |
|---|---|
| `third_party/acorn/build/benchmark_test/results.csv` | Direct synthetic executable test: 20 rows, 14 columns for k=5; native IDs, distances, case/repetition IDs and latency. |
| Temporary adapter `results.csv` | Native batch output consumed by Python; removed with its temporary directory after each invocation. Not a permanent experimental result. |
| `data/processed/query_features.csv` | Prepared query/filter features, including global and exact local selectivity. Used for offline analysis, not as a source of exact runtime planner features. |
| `results/summaries/workload_summary.csv` | Prepared workload-level summary of filter and local-selectivity characteristics. |
| `results/raw/strategy_validation.csv` | Original prefilter/postfilter measurements: 360 rows, 13 columns. |
| `results/summaries/validation/strategy_validation_summary.csv` | Aggregated baseline measurements: 12 strategy/filter rows. |
| `results/raw/acorn_validation.csv` | ACORN measurements: 180 rows, 17 columns, including graph parameters. |
| `results/summaries/validation/acorn_validation_summary.csv` | Six ACORN configuration rows, including parameters and target-recall indicator. |
| `results/raw/combined_strategy_validation.csv` | Concatenated baseline and ACORN records: 540 rows; strategy-specific fields may be blank when not applicable. |
| `results/summaries/validation/combined_strategy_validation_summary.csv` | 18 strategy/filter rows, 14 columns; convenient for preliminary comparisons and plots. |

The permanent raw validation files contain query/filter identifiers, strategy, correlation type, global and exact local selectivity, k, recall, latency, number of returned results, incomplete-result indicator and applicable search parameters. ACORN additionally records M, gamma, M_beta and efConstruction. These files contain metrics, not the full returned neighbor lists. The summary files report query counts, mean/minimum recall, mean/median/P95 latency, failure rate/count, mean result count and mean exact local selectivity. The ACORN-only summary also records its parameters and whether mean recall meets the target. The combined summary does not retain those extra parameter columns; consult the raw files and configuration for parameter details.

## 16. Remaining Limitations and Next Steps

- These are untuned, single-repetition measurements on 30 tuning queries. Formal benchmarking subsequently used five repetitions and held-out evaluation after parameter freezing.
- The baseline and ACORN measurements were collected in separate sessions. Use the same designated machine and controlled execution protocol for final comparisons; record compiler, library versions, CPU and thread settings. The generic native build and Python FAISS package may differ in SIMD/compiler optimization.
- Timings use precomputed masks. Python baselines time their search methods, while ACORN times the native search call only. Neither includes predicate generation or planner overhead; ACORN additionally excludes subprocess startup, serialization and parsing. Do not describe these measurements as end-to-end latency.
- The batch adapter rebuilds its graph per invocation. A persistent native interface or equivalent index reuse mechanism is needed for genuine online adaptive planner latency measurements. Offline grouping of queries is useful but is not equivalent to online execution.
- Exact local selectivity is an offline diagnostic; the planner must estimate it from information available at query time and account for estimation cost.
- Low `corr_005` recall persisted under the selected common graph after tuning. Preserve the distinction between incomplete results and inaccurate results; increasing search breadth alone did not resolve the issue in the tested configuration.
- Verify the final upstream patch list and native test execution on the partner's machine. The Windows build was validated on the original development machine, not independently on a clean installation.

Step 4 implementation and preliminary validation are complete. Step 5 parameter tuning, freezing and held-out benchmarking are also complete; see `experimental_benchmarking.md`. Adaptive planner evaluation remains pending.
