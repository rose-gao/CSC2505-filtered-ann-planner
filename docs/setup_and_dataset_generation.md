# Filtered ANN Planner --- Steps 1 and 2

## 1. Experimental design and repository

### Goal

Investigate whether choosing a filtered approximate nearest-neighbor (ANN) search strategy per query can reduce latency while maintaining a target mean recall@10 of 0.95. Compare exact prefiltering, HNSW postfiltering (standard FAISS), and ACORN in-graph filtering. The planner will use global selectivity and a cheap estimate of local selectivity to choose a strategy.

  ------------------------------------------------------------------------------------------------------------------------------------------
  Setting                             Value
  ----------------------------------- ------------------------------------------------------------------------------------------------------
  Dataset                             SIFT1M, sampled to 10,000 database vectors

  Queries                             100, sampled from the separate SIFT query file

  Dimensions / storage                128 / float32

  Distance                            Squared Euclidean (L2)

  Returned neighbors                  10

  Local neighborhood                  100 nearest unfiltered vectors

  Global selectivities                5%, 25%, 75%

  Metadata conditions                 Uncorrelated and correlated

  Random seed                         42

  Workload                            6 filters × 100 queries = 600 cases; 3 strategies = 1,800 base searches before repetitions or tuning
  ------------------------------------------------------------------------------------------------------------------------------------------

### Repository and implementation plan

-   Python handles data preparation, standard FAISS baselines, experiment orchestration and analysis. ACORN uses a modified FAISS implementation in C++; the integration uses a batched C++ executable called from Python, with search latency measured inside C++.
-   `configs/experiment.yaml` stores experimental settings; `src/` contains implementation modules; `scripts/` contains runnable pipelines, with tuning scripts grouped under `scripts/tuning/`; `tests/` contains unit tests and standalone validation scripts; `docs/` contains design notes; `results/` contains measurements and summaries.
-   Keep raw and generated datasets, virtual environments and generated ACORN build artifacts out of Git. Retain the patched ACORN source in `third_party/acorn/`; its upstream commit and build instructions are recorded in `filtering_strategies.md`. Track code, configuration, documentation and small result summaries.
-   Use internal database row IDs (0--9,999) consistently across vectors, metadata, masks and search results. Preserve original SIFT IDs separately.
-   Final benchmarking: CPU, one thread, 10 warmup searches per configuration and five measured repetitions per query; exclude index construction, file loading, ground truth and logging from search latency. The completed benchmarks use precomputed masks and exclude predicate processing and planner overhead. These costs must be accounted for separately in planner evaluation.

## 2. Dataset, filters, queries and ground truth

### 2.1--2.2 Download, load and sample

Source: [INRIA TexMex corpus](http://corpus-texmex.irisa.fr/). All four downloaded files had the expected sizes: base 516,000,000 bytes, query 5,160,000 bytes, learn 51,600,000 bytes and original ground truth 4,040,000 bytes. Only base and query files are needed. The original ground truth is not valid for our sampled, filtered database.

Each `.fvecs` record contains a 32-bit dimension header followed by 128 float32 values (516 bytes total). The loader uses NumPy memory mapping, checks file size and dimension headers, and samples without replacement using seed 42. Database and query samples come from separate source files. Sampled arrays are contiguous float32; original source IDs are saved for reproducibility.

Validation: database shape `(10000, 128)`, query shape `(100, 128)`, database minimum 0, maximum 184, mean 26.64535; all database and query values finite. Unit tests confirmed binary decoding, sampling without replacement, reproducibility and invalid sample-size handling.

### 2.3 Synthetic metadata

Both metadata columns are permutations of integers 0--9,999. This keeps their value distributions identical and allows exact filter selectivity without ties.

-   **Uncorrelated:** assign a random permutation independently of vector position.
-   **Correlated:** fit k-means to database vectors (20 clusters, 10 initializations, maximum 300 iterations, seed 42). Randomly order clusters and their members, then assign consecutive integer ranks to each cluster's members. Nearby vectors are therefore more likely to have similar attributes. Vector row order is unchanged.

Twenty clusters was chosen because the average cluster size of 500 matches the smallest filter size. K-means does not enforce equal cluster sizes; the rank-based approach handles this naturally.

Validation: both columns have 10,000 unique values, range 0--9,999 and mean 4,999.5. All 20 clusters were populated; sizes ranged from 146 to 725 (mean 500). Unit tests checked permutation validity, reproducibility and consecutive ranks within each cluster.

#### Does the correlation mechanism work?

For each query, retrieve its exact 100 nearest database vectors using FAISS IndexFlatL2. Calculate the mean absolute attribute difference across all distinct unordered pairs within each neighborhood, then average across queries.

  Condition                                         Mean attribute gap
  ----------------------------------------------- --------------------
  Random assignment expectation: (10,000 + 1)/3               3,333.67
  Uncorrelated                                                3,314.87
  Correlated                                                  1,887.03

``` text
Random expectation  ████████████████████  3333.67
Uncorrelated        ████████████████████  3314.87
Correlated          ███████████           1887.03
```

The uncorrelated gap is only 0.56% below the random expectation. The correlated gap is 43.07% smaller than the uncorrelated gap (ratio 0.5693). This supports the intended spatial correlation, though it is a preliminary diagnostic rather than a formal independence test.

### 2.4 Filter generation

For target selectivity `s`, use the predicate `attribute < floor(s * N)`, where `N = 10000`. Store each filter as a Boolean mask aligned with database row IDs. All strategies must use the same eligibility conditions.

  Filter IDs                   Threshold   Eligible count (each)   Actual selectivity
  -------------------------- ----------- ----------------------- --------------------
  `uncorr_005`, `corr_005`           500                     500                   5%
  `uncorr_025`, `corr_025`          2500                    2500                  25%
  `uncorr_075`, `corr_075`          7500                    7500                  75%

All six masks were Boolean arrays of length 10,000 and matched the target counts exactly. Tests checked predicate behavior, selectivity, nesting, invalid inputs and saved masks.

  -----------------------------------------------------------------------------------------
  Selectivity           Observed overlap between conditions   Random membership expectation
  ------------------- ------------------------------------- -------------------------------
  5%                                                     28                              25

  25%                                                   675                             625

  75%                                                  5643                            5625
  -----------------------------------------------------------------------------------------

Overlap was reasonably close to the simple random-membership expectation (`N * s²`); this is a sanity check, not proof of independence. Filters within each condition are nested by construction.

### 2.5 Exact ground truth and local selectivity

For each query, compute squared L2 distances to all database vectors in NumPy using float64 arithmetic. Sort once by distance (ties broken by internal row ID), then reuse that ordering for all six masks. The first ten eligible IDs form the exact filtered ground truth. This avoids repeating distance calculations for every filter and provides an implementation independent of FAISS.

Recall@10 is the number of returned IDs shared with the exact filtered top ten, divided by ten. Distance ties at the cutoff may require special attention in future evaluations.

**Validation:** all 600 query--filter cases returned ten valid, unique, eligible IDs with sorted distances. Independent exact FAISS IndexFlatL2 searches over each eligible subset achieved mean and minimum agreement of 1.0 for every filter. All 6,000 ground-truth IDs therefore agreed as sets of ten per case. Unit tests covered distance calculations, filtered results, local selectivity, ties, insufficient eligible vectors and artifact saving.

#### Local selectivity results

Global selectivity is the eligible fraction of the entire database. Exact local selectivity is the eligible fraction among a query's 100 nearest unfiltered database vectors. The same filter can have very different local selectivities for different queries.

All values below are percentages; standard deviations are in percentage points. Each row summarizes 100 queries.

  Filter          Mean   Std. dev.   Min   Median   Max   Zero-local queries
  ------------ ------- ----------- ----- -------- ----- --------------------
  uncorr_005      5.21        2.09     0        5    10                    1
  corr_005        4.29        8.73     0        0    59                   54
  uncorr_025     24.21        3.99    16       24    34                    0
  corr_025       26.66       31.68     0       13   100                   25
  uncorr_075     74.91        4.65    59       75    84                    0
  corr_075       63.10       36.95     0     77.5   100                    4

For random assignment without replacement, the eligible count in a fixed neighborhood follows a hypergeometric distribution. The expected local mean is global selectivity `s`, and the theoretical standard deviation is `sqrt(s*(1-s)/m * (N-m)/(N-1))`, with `m=100`. The expected standard deviations are 2.17, 4.31 and 4.31 percentage points, respectively. Observed uncorrelated means and deviations are close to these expectations.

``` text
Local selectivity standard deviation (percentage points)
                       Uncorrelated       Correlated
 5% global             █ 2.09             ████ 8.73
25% global             ██ 3.99            ████████████████ 31.68
75% global             ██ 4.65            ██████████████████ 36.95
```

Correlated standard deviations are 4.18×, 7.94× and 7.95× larger, respectively. At 25% global selectivity, the uncorrelated local range is 16--34%, while the correlated range spans 0--100%. At 75%, correlated mean local selectivity is only 63.10%; query neighborhoods need not represent the database uniformly. Its median of 77.5% and low minimum suggest that low-selectivity neighborhoods pull down the mean.

``` text
Zero-local queries (out of 100 per filter)
Global       Uncorrelated        Correlated
 5%          1                   ███████████████████████████ 54
25%          0                   █████████████ 25
75%          0                   ██ 4
```

There are 83 zero-local cases out of 300 correlated query--filter cases, compared with 1 out of 300 uncorrelated cases. These are cases, not necessarily distinct queries across filters. An exact top-100 postfilter search would return no results in these cases, even though hundreds or thousands of eligible vectors exist elsewhere. Approximate HNSW may retrieve different candidates, so this is not a measured HNSW failure rate.

**Implication for the paper:** global selectivity alone does not describe the filtering difficulty of every query. The workload provides a reason to investigate per-query strategy selection. Whether a planner improves latency at comparable recall remains untested. Exact local selectivity is an offline diagnostic, not a free runtime planner feature; the planner must estimate it using a cheap approximate search and account for that cost.

### 2.6 Reproducibility and handoff

The dataset preparation pipeline runs from the repository root (only regenerate data when necessary; preserve the original experimental inputs and manifests for the completed benchmarks):

``` powershell
python -m scripts.prepare_data
python -m pytest tests/ -v
```

The final run succeeded and all tests passed. The pipeline generated 600 query-feature rows, six `(100, 10)` ground-truth arrays per IDs/distances archive, a `(100, 100)` local-neighbor array and a manifest recording 13 processed files.

A fixed query-level split uses seed 43: 30 tuning queries (180 filter cases) and 70 held-out evaluation queries (420 cases). All six cases for each query stay in the same split. Tune search and planner parameters only on tuning queries; freeze settings before evaluating held-out performance. The split is a practical design choice for a lightweight planner, not a requirement; 30 tuning queries may be limiting for a complex model.

  --------------------------------------------------------------------------------------------------------------------------------------------------------------
  Output under `data/processed/`                           Purpose
  -------------------------------------------------------- -----------------------------------------------------------------------------------------------------
  `vectors.npy`, `queries.npy`                             Sampled database and queries

  `sampled_vector_ids.npy`, `sampled_query_ids.npy`        Original SIFT row IDs

  `metadata_uncorrelated.npy`, `metadata_correlated.npy`   Numeric attributes

  `cluster_labels.npy`                                     Offline correlation diagnostics

  `filter_masks.npz`                                       Six named Boolean masks

  `ground_truth_ids.npz`, `ground_truth_distances.npz`     Exact filtered answers

  `local_neighbors.npy`                                    Exact unfiltered top-100 IDs

  `query_features.csv`                                     600 rows: query ID, filter ID, correlation type, target/global selectivity, exact local selectivity

  `query_split.npz`                                        Tuning and evaluation IDs

  `manifest.json`                                          Configuration, environment versions and SHA-256 checksums
  --------------------------------------------------------------------------------------------------------------------------------------------------------------

`results/summaries/workload_summary.csv` stores the per-filter statistics. Keep a tracked reference manifest in `docs/dataset_manifest.json` for comparison with regenerated data. Fixed seeds alone do not guarantee identical results across library versions; compare checksums and, if serialization differs, underlying arrays. The final run confirms manifest creation, not cross-machine reproducibility.

## Limitations and next steps

-   One small SIFT1M subset, 100 queries, one synthetic metadata realization per condition and one nested threshold family. Findings characterize this workload rather than all vector databases or real metadata distributions.
-   The workload summaries use all 100 queries for descriptive analysis; do not use held-out strategy performance to tune parameters.
-   Search-strategy implementation, parameter tuning and held-out benchmarking are complete; see `filtering_strategies.md` and `experimental_benchmarking.md` for details.
-   Steps 1–5 are complete with respect to implementation and experimental runs. Adaptive planner evaluation remains pending. Confirm the repository commit/push and reference manifest are available to both partners; these Git actions were not independently verified here.
