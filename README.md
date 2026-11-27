# A Per-Query Strategy Planner for Filtered ANN Search

CSC2508 Final Research Project

## Overview

This project investigates whether inexpensive per-query estimates of global and local selectivity can predict the most efficient filtering strategy for approximate nearest neighbor search at a target recall.

We compare three filtering strategies:

- Prefiltering using exact search.
- Postfiltering using FAISS HNSW.
- In-graph filtering using ACORN.

The experimental results will be used to develop and evaluate a threshold-based per-query strategy planner.

## Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | SIFT1M subset |
| Number of vectors | 10,000 |
| Number of queries | 100 |
| Distance metric | L2 |
| Top-k | 10 |
| Target recall@10 | 0.95 |
| Selectivities | 5%, 25%, 75% |
| Metadata distributions | Correlated and uncorrelated |
| Base configurations | 18 |

## Output .csv Schema
| Column | Example |
|---|---|
| query_id | 42 | 
| filter_id | corr_025 | 
| strategy | postfilter | 
| correlation_type | correlated | 
| target_selectivity | 0.25 | 
| global_selectivity | 0.25 | 
| local_selectivity_exact | 0.08 | 
| recall_at_10 | 0.90 | 
| latency_ms | 0.42 | 
| num_valid_results | 9 | 
| failed | True | 
| search_params | JSON parameters | 
| repetition | 0 | 

## Installation

Create a Python virtual environment and install the dependencies listed in `requirements.txt`.

Install ACORN library into the 'third_party' directory and navigate to the correct commit hash--

```
git clone https://github.com/guestrin-lab/ACORN.git third_party/acorn
git -C third_party/acorn checkout c259f11cdbec880671658eaa0d8747e2cc9de79d
```

Install sift1M dataset into 'data/raw'. Ensure extracted files are stored in 'data/raw/sift'. Example Windows installation-- 
'''
curl.exe -O ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz\
tar -zxvf sift.tar.gz
'''


## Repository Structure

- `configs/`: Experimental configurations.
- `data/`: Datasets, metadata, queries, and ground truth.
- `src/strategies/`: Filtering strategy implementations.
- `src/planner/`: Per-query strategy planner.
- `scripts/`: Data preparation and experiment execution.
- `results/`: Experimental results and figures.
- `tests/`: Correctness and validation tests.
- `docs/`: Experimental design and technical documentation.

## Project Status

- [ ] Experimental design and repository setup
- [ ] Dataset and ground-truth generation
- [ ] Prefilter and postfilter implementation
- [ ] ACORN integration
- [ ] Parameter tuning and experimental evaluation
- [ ] Per-query strategy planner
- [ ] Planner evaluation and analysis
- [ ] Final research report

## Reproducibility

All experimental settings will be stored in configuration files. Dataset sampling, metadata generation, and query selection will use fixed random seeds. Per-query experimental results will be retained to support reproducible evaluation of the strategy planner.