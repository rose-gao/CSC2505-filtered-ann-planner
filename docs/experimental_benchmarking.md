# Experimental Benchmarking — Step 5

## 1. Overview

Following dataset preparation and preliminary strategy validation, Step 5 establishes a controlled comparison of exact prefiltering, HNSW postfiltering and ACORN in-graph filtering. The objective is to minimize search latency while maintaining mean recall@10 of at least 0.95. The results provide the baseline measurements for the adaptive planner, not an evaluation of the planner itself.

See `setup_and_dataset_generation.md` for the workload and `filtering_strategies.md` for implementation, native build instructions and preliminary results. The experiments below use the same 10,000 SIFT vectors, 100 queries, squared L2 distance and six filters (correlated and uncorrelated metadata at 5%, 25% and 75% selectivity).

## 2. Benchmark infrastructure and protocol

The saved query split contains 30 tuning queries and 70 held-out evaluation queries (seed 43). All six filter cases for a query belong to the same split. Search parameters are chosen using only tuning queries; the held-out measurements are collected after freezing those parameters.

| Setting | Value |
|---|---|
| Requested neighbors | 10 |
| Target mean recall | 0.95 |
| Threads | 1 (FAISS, native OpenMP and controlled numerical-library thread pools) |
| Warmups | 10 per configuration |
| Measured repetitions | 5 per query/configuration |
| Tuning searches per configuration | 150 |
| Held-out searches per configuration | 350 |

A configuration is a strategy, filter and parameter combination. The benchmark builds or prepares the strategy, warms up on the first ten queries of the relevant split, and measures all queries in repetition-major order. ACORN builds a native graph for each batch; the graph is reused within that batch. The final common graph parameters do not imply a persistent graph across invocations.

Python latency measures the strategy's search method using `perf_counter_ns`; ACORN measures its native search call using `steady_clock`. Index construction, dataset loading, correctness checks, metric calculation and logging are excluded. ACORN also excludes subprocess startup, serialization and parsing. All strategies receive precomputed masks; predicate generation, feature estimation and planner overhead are not included. These are search-only timings, not end-to-end database latency.

### 2.1. Implementation

| File | Responsibility |
|---|---|
| `src/benchmark.py` | Load and validate prepared data, resolve parameters, construct strategies, run configurations and record measurements. `run_configuration()` is the shared execution entry point. |
| `src/metrics.py` | Calculate recall, incomplete-result indicators and latency summaries at query and configuration levels. |
| `src/validation.py` | Shared archive loading and independent result validity checks, including eligibility and squared L2 distance verification. |
| `src/tuning.py` | Generate candidates, attach configuration metadata and select parameters at a recall target. |
| `tests/validate_benchmark.py` | Preliminary end-to-end benchmark validation on tuning queries (2,700 measured searches). |
| `tests/test_benchmark.py`, `tests/test_metrics.py` | Automated checks of execution and measurement handling. |

Every measured result is checked for valid, unique, eligible IDs, valid sorted distances and at most ten neighbors. Recall is the fraction of exact filtered top-ten IDs retrieved, with denominator ten even for incomplete results. Failure means fewer than ten returned neighbors; it does not mean recall below 0.95. A full result can still have poor recall.

The benchmark produces one raw row per measured search, a query-level summary across repetitions, and a configuration-level summary across queries and repetitions. P95 latency is the 95th percentile of measured search latencies, not a confidence interval. Query-level mean latency is the appropriate starting point for offline planner comparisons.

## 3. Parameter tuning in chronological order

The preliminary validation used initial settings and one repetition. It showed that fixed postfilter candidate counts could be insufficient for restrictive correlated filters and that ACORN could return ten eligible but inaccurate neighbors. Formal tuning therefore explores both search effort and, for ACORN, graph structure.

For each strategy/filter, choose the lowest mean latency among candidates meeting mean recall >= 0.95. If none qualifies, retain the highest-recall candidate, breaking ties by latency (and using a deterministic parameter ID tie-break). A fallback is explicitly marked as not meeting the target. Prefiltering has no search parameters to tune.

| Stage | Configurations | Measured searches | Purpose |
|---|---:|---:|---|
| A: Initial grid | 132 | 19,800 | Establish search-effort tradeoffs |
| B: Refinement | 34 | 5,100 | Explore difficult filters and cheaper settings |
| C: Graph consistency | 34 | 5,100 | Compare common ACORN graph settings |
| Final confirmation | 18 | 2,700 | Remeasure selected configurations |
| Held-out evaluation | 18 | 6,300 | Evaluate frozen settings on unseen queries |

Total: 39,000 measured searches, excluding warmups and preliminary validation. Stages A–C cover 200 distinct strategy/filter/parameter configurations.

### 3.1. Stage A — Initial tuning

`scripts/tuning/tune_parameters.py` evaluates six exact prefilter configurations, 90 postfilter configurations (15 per filter) and 36 ACORN configurations (six per filter).

Postfiltering keeps HNSW M=32 and efConstruction=200 fixed. It varies efSearch (search breadth) over 64, 128, 256, 512 and 1024, and candidate count over 50, 100, 200, 500 and 1000. Only pairs with candidate count <= efSearch are used, not the full Cartesian product. ACORN keeps M=32, gamma=12 and M_beta=32 fixed and varies efSearch over 32, 64, 128, 256, 512 and 1024.

This stage establishes initial latency/recall tradeoffs and identifies where the tested range is insufficient or unnecessarily expensive. Its provisional selections are not the final frozen parameters. Outputs include `parameter_tuning_summary.csv` and `selected_parameters.csv` in `results/summaries/tuning/`.

### 3.2. Stage B — Targeted refinement

`scripts/tuning/refine_parameters.py` reads Stage A's summary and adds 34 configurations without repeating existing candidates.

- For postfiltering under `corr_005` and `corr_025`, expand candidate counts to 2,000, 4,000, 8,000 and 10,000, with efSearch 2048, 4096, 8192 and 10000 respectively. Restrictive correlated filters may require retrieving a large fraction of the database before finding enough eligible neighbors.
- For `uncorr_025` and `uncorr_075`, try cheaper postfilter settings (efSearch 32, candidate counts 20 and 30).
- For ACORN, investigate graph expansion and pruning under `corr_005` (gamma values 1, 4, 8, 12 and 16 and M_beta values 16, 32 and 64 across the tested combinations), and lower search effort (efSearch 16 and 24) on the other five filters.

The refinement tests whether more search effort can recover recall and whether cheaper searches can preserve it. The combined 166-configuration summary is `combined_parameter_tuning_summary.csv`; `refinement_selected_parameters.csv` records the provisional best choices.

### 3.3. Stage C — Common ACORN graph

Selecting a different graph for every filter would complicate a planner that should choose strategies at query time. `scripts/tuning/confirm_parameters.py` adds 34 missing configurations for M=32, gamma=12, M_beta=16 across the six filters, using efSearch values 16, 24, 32, 64, 128 and 256 where not already measured. It combines all 200 candidates and compares graph settings with complete filter coverage.

For each graph, select the best query-time setting per filter using the recall rule. Rank graphs first by the number of filters meeting the target and then by mean latency across filters.

| M / gamma / M_beta | Filters meeting target | Mean recall | Worst workload recall | Mean latency (ms) |
|---|---:|---:|---:|---:|
| 32 / 12 / 32 | 5/6 | 0.8933 | 0.5200 | 0.0490 |
| 32 / 12 / 16 | 5/6 | 0.9561 | 0.8700 | 0.0746 |

The selected graph is 32/12/32 because both graphs qualify on five filters and it has lower mean latency. The alternative has better aggregate and worst-workload recall; the chosen rule prioritizes workload coverage and speed rather than maximizing aggregate recall. This tradeoff matters when interpreting ACORN's later results. Neither graph meets the target on every filter.

`acorn_graph_comparison.csv` preserves this comparison, `all_parameter_tuning_summary.csv` preserves all candidate measurements at configuration level, and `results/summaries/consistent_selected_parameters.csv` records the 18 selected configurations (one per strategy/filter). The latter remains at the summary root because it is part of the frozen provenance chain.

## 4. Final confirmation and frozen parameters

`scripts/tuning/freeze_parameters.py` first remeasures the 18 selected configurations on the same 30 tuning queries, producing 2,700 searches. This is a repeatability check, not an independent test set. Seventeen configurations meet the target; ACORN under `corr_005` remains at 0.52 mean recall despite returning ten results per search. The selected parameters are then frozen without consulting held-out outcomes.

### 4.1. Final parameter settings

Prefilter uses the NumPy exact backend. Postfilter uses M=32 and efConstruction=200 for all filters. ACORN uses M=32, gamma=12 and M_beta=32 (native efConstruction=384) for all filters. Only the query-time settings below vary by workload.

| Filter | Postfilter efSearch | Postfilter candidates | ACORN efSearch |
|---|---:|---:|---:|
| corr_005 | 4096 | 4000 | 64 |
| corr_025 | 2048 | 2000 | 16 |
| corr_075 | 512 | 500 | 32 |
| uncorr_005 | 512 | 500 | 16 |
| uncorr_025 | 64 | 50 | 16 |
| uncorr_075 | 32 | 20 | 16 |

### 4.2. `configs/tuned_parameters.yaml`

This is the authoritative configuration for final experiments and offline planner comparisons. It records:

- Frozen status, selection objective, recall target, tuning query IDs and split sizes.
- Common ACORN graph settings and all 18 strategy/filter parameter IDs and parameter dictionaries.
- Original selection recall/latency, final confirmation recall/latency/P95/failure rate, target status and selection reason.
- Source paths, freeze timestamp and SHA-256 checksums of the selection CSV, confirmation raw CSV, confirmation summary and experiment configuration.

Do not edit this file to improve held-out results. `configs/experiment.yaml` contains the general workload settings and initial strategy defaults; it is not a substitute for the frozen configuration. The final runner checks provenance before evaluation. The confirmation query-level table is useful for planner training because it uses the same frozen settings as the held-out results.

## 5. Held-out evaluation

`scripts/run_experiments.py` loads the frozen configuration and prepared artifacts, checks the query split and provenance, and evaluates all 18 configurations on the 70 held-out queries. It performs 180 warmups and 6,300 measured searches (18 × 70 × 5), with no tuning queries searched in this run.

The raw table has 6,300 rows and 20 columns; the query-level table has 1,260 rows (three strategies × six filters × 70 queries); the configuration summary has 18 rows. Coverage, result validity and frozen input integrity checks passed. Fourteen of the 18 configurations meet the recall target on held-out queries, compared with 17 on tuning confirmation. This illustrates why tuning performance alone is insufficient.

### 5.1. Final results by workload

Each cell below reports mean recall / mean search latency in milliseconds. Bold identifies the fastest strategy meeting mean recall >= 0.95 within that workload.

| Filter | Prefilter | Postfilter | ACORN |
|---|---|---|---|
| corr_005 | **1.0000 / 0.0865** | 0.9929 / 14.8385 | 0.5800 / 0.0931 |
| corr_025 | **1.0000 / 0.7258** | 0.9514 / 4.2621 | 0.9386 / 0.0383 |
| corr_075 | 1.0000 / 2.0134 | 1.0000 / 0.4871 | **0.9700 / 0.0563** |
| uncorr_005 | 1.0000 / 0.0876 | 1.0000 / 0.4963 | **0.9814 / 0.0368** |
| uncorr_025 | 1.0000 / 0.7347 | 0.9400 / 0.0710 | **0.9843 / 0.0383** |
| uncorr_075 | 1.0000 / 2.0210 | **0.9871 / 0.0509** | 0.9371 / 0.0357 |

### 5.2. Main observations

- **Prefiltering is reliable but scales with eligible set size.** It achieves perfect recall and no incomplete results on all workloads. At 5% selectivity it takes about 0.087 ms, versus about 2.02 ms at 75%. It is the fastest qualifying strategy for correlated 5% and 25% filters.
- **Postfiltering is sensitive to filter/query alignment.** Under correlated 5%, retrieving 4,000 candidates achieves 0.9929 recall but takes 14.84 ms on average, much slower than exact prefiltering. Under uncorrelated 75%, only 20 candidates are needed by the frozen setting and postfiltering is the fastest qualifying strategy (0.0509 ms). The uncorrelated 25% setting falls to 0.94 recall with a 25.71% incomplete-result rate.
- **ACORN is fast but does not always retrieve the correct neighbors.** It is the fastest qualifying strategy for correlated 75% and uncorrelated 5% and 25%. It returns ten eligible neighbors in every measured search, yet correlated 5% recall is only 0.58. This is a retrieval-quality problem, not an eligibility or incomplete-result failure. Restricted graph reachability is a possible explanation, not a demonstrated cause. Correlated 25% and uncorrelated 75% also fall below target (0.9386 and 0.9371).
- **No strategy is universally best at the recall target.** The fastest qualifying strategy changes with selectivity and metadata correlation. These six workloads support investigating adaptive selection, but are too sparse to establish exact crossover points or generalize to all databases.

There are 125 incomplete postfilter searches, corresponding to 25 distinct query/filter cases across five repetitions. Neither prefilter nor ACORN has incomplete searches. Across repetitions, recall and result count are consistent within each query/strategy/filter case; this does not establish identical neighbor IDs or identical latency.

## 6. Analysis and implications for the planner

`scripts/analyze_experiments.py` reads the final manifest, frozen settings and held-out summaries, verifies recorded inputs, and generates six derived CSV tables and six figures without executing new searches. It writes tables to `results/summaries/analysis/` and figures to `results/figures/`.

### 6.1. Fixed strategies and workload-level selection

The following comparison weights all six workloads equally. Each fixed strategy uses its own frozen per-filter settings, rather than a single query-time parameter setting for all workloads.

| Policy | Mean recall | Mean latency (ms) | Failure rate | Workloads meeting target | Speedup vs prefilter |
|---|---:|---:|---:|---:|---:|
| Always Prefilter | 1.0000 | 0.9448 | 0.0000 | 6/6 | 1.00× |
| Always Postfilter | 0.9786 | 3.3677 | 0.0595 | 5/6 | 0.28× |
| Always ACORN | 0.8986 | 0.0498 | 0.0000 | 3/6 | 18.99× |
| Tuning-derived rule | 0.9686 | 0.0487 | 0.0000 | 4/6 | 19.42× |
| Held-out reference | 0.9871 | 0.1658 | 0.0000 | 6/6 | 5.70× |

The tuning-derived rule chooses the fastest qualifying strategy for each workload using final tuning confirmation only: prefilter for `corr_005` and ACORN for the other five filters. Applied unchanged to held-out measurements, it achieves 0.9686 aggregate recall and a 19.42× search-only speedup over prefilter, but misses the target on two workloads. Aggregate recall above 0.95 does not guarantee every workload meets the target.

The held-out reference selects the fastest qualifying strategy using held-out workload means. It meets all six targets and is 5.70× faster than prefilter. It is a retrospective reference, not a deployable policy or a per-query oracle. Both rules assume workload identity is known and use the already tuned per-workload settings. Neither includes feature estimation or decision overhead.

### 6.2. Recall threshold sensitivity

Using the same frozen held-out measurements, change the required workload mean recall and recompute the fastest qualifying strategy. This is not a new tuning experiment.

| Target | Prefilter wins | Postfilter wins | ACORN wins | Selected mean recall | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|
| 0.95 | 2 | 1 | 3 | 0.9871 | 0.1658 |
| 0.98 | 2 | 2 | 2 | 0.9921 | 0.2376 |
| 0.99 | 5 | 1 | 0 | 1.0000 | 0.6905 |
| 1.00 | 5 | 1 | 0 | 1.0000 | 0.6905 |

Higher recall requirements favor exact prefiltering; ACORN is no longer selected at 0.99 or 1.00 with these frozen settings. A different tuning target could produce different parameter choices. The planner should therefore be evaluated at an explicitly stated recall target.

### 6.3. Local selectivity

Exact local selectivity is the fraction of eligible vectors among the exact unfiltered top 100 neighbors. The correlated workloads have much more variation in this feature than uncorrelated workloads, even at identical global selectivity. The analysis relates exact local selectivity to per-query recall within each strategy/filter and records Pearson correlations where both variables vary. Undefined correlations (for example, constant perfect recall) are not evidence of no relationship.

The feature is useful for diagnosing filtering difficulty, but does not fully explain ACORN's retrieval errors. Global selectivity alone cannot capture query-specific difficulty either. The planner should test whether a cheap approximate local estimate improves decisions, rather than assume that the exact diagnostic is available for free.

## 7. Figures

All six figures are saved in PNG and PDF formats. Use PDF for the paper where possible. C/U denote correlated/uncorrelated metadata.

| Filename stem | Interpretation |
|---|---|
| `heldout_recall` | Mean recall by strategy and workload; the 0.95 line marks the workload target. Shows ACORN's restrictive correlated weakness and other target misses. |
| `heldout_latency` | Mean search latency on a logarithmic scale, with black P95 markers (not confidence intervals). Shows the high cost of restrictive correlated postfiltering. |
| `recall_latency_tradeoff` | Joint recall/latency comparison of frozen configurations; prefer low latency while satisfying recall. |
| `strategy_selection` | Compares workload choices based on tuning confirmation and retrospective held-out outcomes; illustrates generalization differences. |
| `recall_threshold_sensitivity` | Changes in strategy selection and performance as the required recall increases, without retuning. |
| `local_selectivity_analysis` | Six workload panels relating exact local selectivity to query recall; marker sizes reflect overlapping observations. Recall is in increments of 0.1 for k=10; the 0.95 line is a reference, not a per-query guarantee. |

## 8. Important files for planner development and the report

Paths below reflect the reorganized repository. Intermediate tuning and preliminary validation files are retained as evidence, but are not necessary for routine planner evaluation.

| File | Purpose |
|---|---|
| `configs/tuned_parameters.yaml` | Authoritative frozen parameters and tuning confirmation metrics. |
| `data/processed/query_split.npz` | Tuning/evaluation query IDs; keep all cases of a query together. |
| `data/processed/query_features.csv` | Query/filter IDs, global selectivity and exact local diagnostic; 600 rows across both splits. |
| `results/summaries/tuning/final_parameter_validation_queries.csv` | 540 query-level tuning rows under frozen settings; use for planner training/selection. |
| `results/summaries/final_parameter_validation_summary.csv` | 18 tuning confirmation configurations; workload-level baseline. |
| `results/summaries/query_level_summary.csv` | 1,260 held-out query-level rows; use to evaluate offline planner choices. |
| `results/summaries/experiment_summary.csv` | 18 final configurations; main report table, including mean/min recall, mean/median/P95 latency and failure metrics. |
| `results/summaries/workload_selection_reference.csv` | Retrospective fastest qualifying strategy per held-out workload. |
| `results/raw/experiment_results.csv` | All 6,300 measured searches; use for repetition-level or tail latency analysis. |
| `results/summaries/experiment_manifest.json` | Environment, experiment settings, input/output provenance and checksums. |
| `results/summaries/analysis/aggregate_strategy_comparison.csv` | Fixed strategies and two workload rules, aggregate recall/latency/failure and speedups. |
| `results/summaries/analysis/tuning_evaluation_comparison.csv` | Tuning versus held-out performance under frozen settings. |
| `results/summaries/analysis/tuning_workload_rule.csv` | Tuning-derived choices and their held-out performance. |
| `results/summaries/analysis/recall_threshold_summary.csv`, `recall_threshold_winners.csv` | Aggregate and per-workload threshold sensitivity. |
| `results/summaries/analysis/local_selectivity_analysis.csv` | Within-workload local selectivity/recall statistics. |

Raw measurements include split, strategy, filter_id, parameter_id, query_id, repetition, correlation type, global and exact local selectivity, k, recall, latency, result count, failure and applicable parameters. They do not contain full neighbor lists. Query summaries group by strategy/filter/parameter/query and include mean recall, mean latency, latency variability and failure statistics. Join features by query_id and filter_id; include strategy and parameter_id when matching performance records. Do not join on query_id alone.

## 9. Running instructions

Run from the repository root with the Python virtual environment active, requirements installed and the native ACORN executable built as described in `filtering_strategies.md`. Keep the existing prepared data and frozen evidence. If reproducing on another machine, verify the dataset manifest and native build; timings will vary. The original manifest contains machine-specific paths, so cross-machine path handling may require adjustment without changing the archived evidence.

### 9.1. Safe checks on the completed repository

```powershell
python -m pytest tests/ -q
python -m scripts.tuning.tune_parameters --dry-run
python -m scripts.tuning.refine_parameters --dry-run
python -m scripts.tuning.confirm_parameters --dry-run
python -m scripts.tuning.freeze_parameters --dry-run
python -m scripts.run_experiments --dry-run
```

Expected planned configuration counts: 132, 34, 34, 18 and 18 respectively. Dry runs check plans and relevant dependencies without executing measured searches. Check native test skip counts as well as failures. The regression suite and dry runs passed after repository reorganization.

To regenerate derived tables and figures from existing measurements (back up previous derived outputs if needed):

```powershell
python -m scripts.analyze_experiments
```

### 9.2. Full reproduction in a separate working copy only

The following commands describe the original sequence using the relocated module paths. They can overwrite experimental evidence; Stage A can replace the frozen YAML with provisional selections. Do not execute them in the completed repository merely to verify the cleanup. Start with a separate copy, preserve original results, and use the same prepared inputs and configuration. The freeze script requires an appropriate unfrozen working state.

```powershell
python -m scripts.tuning.tune_parameters
python -m scripts.tuning.refine_parameters
python -m scripts.tuning.confirm_parameters
python -m scripts.tuning.freeze_parameters --confirm
python -m scripts.tuning.freeze_parameters --freeze
python -m scripts.run_experiments
python -m scripts.analyze_experiments
```

The first three scripts generate candidate summaries in `results/summaries/tuning/`; the confirmation/freeze steps preserve the selected and final confirmation summary at the summary root. Raw results remain in `results/raw/`. Do not move or edit the files referenced by frozen checksums or the final experiment manifest. Full reruns are not expected to reproduce identical latency values or byte-identical output manifests.

## 10. Planner handoff and limitations

The next step is to develop a per-query planner using only tuning data for fitting rules, thresholds and feature choices. Use the saved frozen tuning query summaries as labels or performance references. Evaluate the fixed planner on the held-out query summaries by selecting the row corresponding to its chosen strategy for each query/filter case. Report mean recall, latency, failure rate and per-workload target attainment against the fixed strategies and tuning-derived workload rule. A retrospective per-query reference may be computed separately, but must not be presented as a deployable policy.

Estimate local selectivity using a cheap unfiltered ANN candidate search (the HNSW adapter exposes `search_candidates()`) and measure the cost of that estimate and the decision logic. Exact local neighbors and exact local selectivity are diagnostic references only. If a candidate search is reused for postfiltering, account for its cost once and describe the reuse. Offline lookup of recorded strategy latency is not a measurement of an online planner. ACORN currently lacks a persistent native interface; launching a subprocess and rebuilding a graph per query would introduce substantial additional overhead.

The workload-specific frozen settings assume filter identity is known. If the planner does not know the correlation category at runtime, explain how it chooses query-time settings without using unavailable labels. Keep the held-out split untouched for fitting; the already observed baseline results are descriptive, not a basis for further tuning. Any new choices based on held-out performance require a fresh evaluation set for an independent test.

Other limitations include the small dataset and query sample, synthetic metadata, only three global selectivities, fixed execution order, five repetitions, differing native/Python timing boundaries and possible compiler/SIMD differences. The original proposal envisaged larger datasets and more selectivity levels; the implemented scope is a controlled small-scale study. The results demonstrate workload-dependent tradeoffs, not universal crossover thresholds or proven planner speedups. At search latencies of tens of microseconds, even modest feature estimation overhead could eliminate the apparent gains.

Step 5 benchmarking is complete. Planner implementation and evaluation remain separate work. Preserve the original frozen parameters, data split, raw results and manifests when handing the repository to the next contributor.
