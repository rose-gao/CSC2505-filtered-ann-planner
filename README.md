# Filtered ANN Query Planner — CSC2508

This project investigates whether selecting a filtered approximate nearest-neighbor (ANN) search strategy per query can reduce search latency while maintaining a target mean recall@10 of 0.95. The proposed planner uses global selectivity and an inexpensive estimate of local selectivity to choose between three strategies:

- **Prefiltering:** exact NumPy search over eligible vectors.
- **Postfiltering:** FAISS HNSW search followed by metadata filtering.
- **In-graph filtering:** ACORN search with eligibility considered during graph traversal.

## Project status

Dataset preparation, strategy implementation, correctness validation, parameter tuning, parameter freezing and held-out benchmarking are complete. Per-query planner development and evaluation are the next stage. The existing results are baseline measurements, not evidence of a completed planner's performance.

The workload uses 10,000 sampled SIFT1M database vectors and 100 separate queries (128 dimensions, squared L2 distance, k=10). Six filters combine 5%, 25% and 75% global selectivity with correlated and uncorrelated metadata. The fixed query split contains 30 tuning queries and 70 held-out evaluation queries. Final benchmarking uses one thread, ten warmups per configuration and five measured repetitions per query.

## Documentation

| Document | Contents |
|---|---|
| [Setup and dataset generation](docs/setup_and_dataset_generation.md) | Dataset preparation, metadata, filters, ground truth and query split. |
| [Filtering strategies](docs/filtering_strategies.md) | Strategy implementations, ACORN Windows build instructions and preliminary validation. |
| [Experimental benchmarking](docs/experimental_benchmarking.md) | Benchmark infrastructure, tuning stages, frozen parameters, final results, figures and planner handoff. |

## Repository structure

```text
configs/                    Experiment settings and frozen parameters
cpp/                        Native ACORN benchmark executable source
data/raw/sift/              Original SIFT files (local)
data/processed/             Prepared workload and ground truth
src/                        Dataset, metrics, validation and benchmark modules
src/strategies/             Prefilter, postfilter and ACORN implementations
scripts/                    Data preparation, final evaluation and analysis
scripts/tuning/             Initial tuning, refinement, confirmation and freezing
tests/                      Unit tests and standalone validation scripts
third_party/acorn/          Vendored, patched ACORN library
docs/                       Technical documentation and reference manifest
results/raw/                Raw experimental measurements
results/summaries/          Final summaries and experiment manifest
    analysis/               Derived comparisons and planner diagnostics
    tuning/                 Intermediate tuning summaries
    validation/             Preliminary validation summaries
results/figures/            Final plots (PNG and PDF)
```

## Setup

The experiments were developed on Windows using Python and a native MSYS2 UCRT64 ACORN build. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For native ACORN searches, follow Sections 11–12 of [filtering_strategies.md](docs/filtering_strategies.md) to install the toolchain and configure the vendored source. Once CMake is configured, run `bash scripts/build_acorn.sh` from the UCRT64 terminal. The Python adapter expects `third_party/acorn/build/acorn_benchmark.exe` and compatible runtime DLLs; the runtime directory is configured in `configs/experiment.yaml`. A clean-machine build has not been independently verified.

If prepared data is unavailable, obtain the SIFT base and query files from the [INRIA TexMex corpus](http://corpus-texmex.irisa.fr/) and follow the dataset documentation before running `python -m scripts.prepare_data`. Prefer the original prepared artifacts for reproducing existing results; do not regenerate them unnecessarily. Compare regenerated artifacts against `docs/dataset_manifest.json`.

## Quick start: verify and analyze existing experiments

Create a Python virtual environment and install the dependencies listed in `requirements.txt`.

Run from the repository root with the virtual environment activated:

```powershell
python -m pytest tests/ -q
python -m scripts.run_experiments --dry-run
python -m scripts.analyze_experiments
```

The dry run checks the frozen configuration and plans 6,300 held-out measurements without executing the experiment. Analysis reads existing results and regenerates six analysis tables and six figures (PNG and PDF), without new searches. Native tests may be skipped if the executable is unavailable; inspect the pytest skip count.

The tuning pipeline can also be checked without running searches:

```powershell
python -m scripts.tuning.tune_parameters --dry-run
python -m scripts.tuning.refine_parameters --dry-run
python -m scripts.tuning.confirm_parameters --dry-run
python -m scripts.tuning.freeze_parameters --dry-run
```

**Do not rerun full tuning or freezing in the completed experimental repository.** These commands can overwrite existing evidence or frozen settings. Use a separate working copy for full reproduction and follow the benchmarking documentation. Preserve the original configurations, manifests and result files.

## Key results

Final held-out results under frozen parameters (equal weight per workload):

| Strategy or reference policy | Mean recall@10 | Mean latency (ms) | Workloads meeting 0.95 recall |
|---|---:|---:|---:|
| Always prefilter | 1.0000 | 0.9448 | 6/6 |
| Always postfilter | 0.9786 | 3.3677 | 5/6 |
| Always ACORN | 0.8986 | 0.0498 | 3/6 |
| Tuning-derived workload rule | 0.9686 | 0.0487 | 4/6 |
| Retrospective held-out reference | 0.9871 | 0.1658 | 6/6 |

No single strategy is fastest at the recall target across all six workloads. Prefiltering is reliable and competitive for restrictive correlated filters; postfiltering can become expensive when eligible candidates are difficult to find; ACORN is often fast but achieves only 0.58 mean recall on the correlated 5% workload despite returning ten eligible results per query.

The tuning-derived rule is a workload-level baseline, not a per-query planner. The retrospective reference uses held-out outcomes and is not deployable. Timings exclude predicate generation, feature estimation and planner overhead; ACORN timings also exclude subprocess startup, serialization and graph construction. These results motivate planner evaluation but do not establish end-to-end speedups.

## Planner handoff: where to start

Read the benchmarking documentation, especially Sections 6, 8 and 10. The most useful files are:

| File | Purpose |
|---|---|
| `configs/tuned_parameters.yaml` | Frozen parameters for all 18 strategy/filter configurations, tuning metrics and provenance. |
| `data/processed/query_split.npz` | Fixed tuning and evaluation query IDs. |
| `data/processed/query_features.csv` | Global selectivity and exact local selectivity diagnostics for all 600 query/filter cases. |
| `results/summaries/tuning/final_parameter_validation_queries.csv` | 540 tuning query-level measurements under frozen settings; use for planner development. |
| `results/summaries/query_level_summary.csv` | 1,260 held-out query-level measurements; use for offline planner evaluation. |
| `results/summaries/experiment_summary.csv` | Final recall, latency and failure statistics for 18 configurations. |
| `results/summaries/workload_selection_reference.csv` | Retrospective workload-level comparison at the recall target. |
| `results/summaries/analysis/` | Aggregate comparisons, threshold sensitivity, tuning rule and local selectivity analysis. |
| `results/summaries/experiment_manifest.json` | Final experiment provenance and file checksums. |
| `results/figures/` | Six plots for results and discussion. |

Tune the planner using only the tuning queries and freeze its decisions before held-out evaluation. Estimate local selectivity using query-time information (for example, `PostfilterStrategy.search_candidates()`); do not use exact local selectivity as a free runtime feature. Account for estimation and decision costs when comparing latency. The existing ACORN batch adapter supports offline evaluation but is not a persistent online index interface.

## Third-party software

ACORN is vendored from [guestrin-lab/ACORN](https://github.com/guestrin-lab/ACORN), commit `c259f11cdbec880671658eaa0d8747e2cc9de79d`, with local integration fixes. Retain its upstream README and license notices. See the filtering strategy documentation for the build and patch details.

Reference: [ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data](https://dl.acm.org/doi/10.1145/3654923), SIGMOD 2024.
