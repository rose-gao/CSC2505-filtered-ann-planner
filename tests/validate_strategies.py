
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import yaml

from src.metrics import (
    recall_at_k,
    is_failure,
    timed_search,
)
from src.strategies.base import SearchResult
from src.strategies.prefilter import PrefilterStrategy
from src.strategies.postfilter import PostfilterStrategy


ROOT = Path(__file__).resolve().parents[1]


def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Load a NumPy archive into a dictionary."""

    with np.load(path, allow_pickle=False) as saved:
        return {
            key: saved[key]
            for key in saved.files
        }


def validate_result(
    result: SearchResult,
    vectors: np.ndarray,
    query: np.ndarray,
    filter_mask: np.ndarray,
    k: int,
) -> None:
    """Independently validate a filtered search result."""

    ids = result.ids
    distances = result.distances

    if ids.ndim != 1 or distances.ndim != 1:
        raise ValueError("Search results must be 1D")

    if len(ids) != len(distances):
        raise ValueError("IDs and distances have different lengths")

    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Result IDs must be integers")

    if not np.issubdtype(distances.dtype, np.floating):
        raise ValueError("Distances must be floating point")

    if len(ids) > k:
        raise ValueError("Strategy returned more than k results")

    if np.any(ids < 0) or np.any(ids >= len(vectors)):
        raise ValueError("Result contains invalid database IDs")

    if len(np.unique(ids)) != len(ids):
        raise ValueError("Result contains duplicate IDs")

    if not np.all(filter_mask[ids]):
        raise ValueError("Result contains ineligible vectors")

    if not np.all(np.isfinite(distances)):
        raise ValueError("Result contains non-finite distances")

    if np.any(distances < 0):
        raise ValueError("Result contains negative distances")

    if np.any(np.diff(distances) < 0):
        raise ValueError("Result distances are not sorted")

    # Independently recompute squared L2 distances in float64.
    differences = (
        vectors[ids].astype(np.float64)
        - query.astype(np.float64)
    )

    expected_distances = np.sum(
        differences * differences,
        axis=1,
    )

    np.testing.assert_allclose(
        distances,
        expected_distances,
        rtol=1e-5,
        atol=1e-5,
        err_msg="Returned distances do not match squared L2",
    )


def warmup_strategies(
    strategies: dict,
    queries: np.ndarray,
    tuning_ids: np.ndarray,
    masks: dict[str, np.ndarray],
    k: int,
    num_warmup: int,
) -> None:
    """Execute untimed warmup searches for each configuration."""

    warmup_ids = tuning_ids[:num_warmup]

    for strategy in strategies.values():
        for mask in masks.values():
            for query_id in warmup_ids:
                strategy.search(
                    queries[query_id],
                    mask,
                    k=k,
                )


def summarize_results(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate preliminary validation measurements."""

    summary = (
        results.groupby(
            [
                "strategy",
                "filter_id",
                "correlation_type",
                "global_selectivity",
            ],
            as_index=False,
        )
        .agg(
            num_queries=("query_id", "count"),
            mean_recall=("recall_at_k", "mean"),
            min_recall=("recall_at_k", "min"),
            mean_latency_ms=("latency_ms", "mean"),
            median_latency_ms=("latency_ms", "median"),
            p95_latency_ms=(
                "latency_ms",
                lambda x: x.quantile(0.95),
            ),
            failure_rate=("failure", "mean"),
            num_failures=("failure", "sum"),
            mean_num_results=("num_results", "mean"),
            mean_local_selectivity=(
                "local_selectivity_exact",
                "mean",
            ),
        )
    )

    return summary


def main():
    # --------------------------------------------------
    # 1. Load experiment configuration
    # --------------------------------------------------

    config_path = ROOT / "configs" / "experiment.yaml"

    with config_path.open("r") as file:
        config = yaml.safe_load(file)

    dataset_config = config["dataset"]
    search_config = config["search"]
    benchmark_config = config["benchmark"]
    postfilter_config = config["strategy_parameters"]["postfilter"]

    k = search_config["k"]

    faiss.omp_set_num_threads(
        benchmark_config["num_threads"]
    )

    # --------------------------------------------------
    # 2. Load prepared experimental artifacts
    # --------------------------------------------------

    processed_dir = ROOT / "data" / "processed"

    vectors = np.load(
        processed_dir / "vectors.npy",
        allow_pickle=False,
    )

    queries = np.load(
        processed_dir / "queries.npy",
        allow_pickle=False,
    )

    masks = load_npz(
        processed_dir / "filter_masks.npz"
    )

    ground_truth_ids = load_npz(
        processed_dir / "ground_truth_ids.npz"
    )

    query_split = load_npz(
        processed_dir / "query_split.npz"
    )

    tuning_ids = query_split["tuning"]
    evaluation_ids = query_split["evaluation"]

    query_features = pd.read_csv(
        processed_dir / "query_features.csv"
    )

    query_features = query_features.set_index(
        ["query_id", "filter_id"],
        verify_integrity=True,
    )

    # --------------------------------------------------
    # 3. Validate artifact consistency
    # --------------------------------------------------

    expected_vector_shape = (
        dataset_config["num_vectors"],
        dataset_config["dimension"],
    )

    expected_query_shape = (
        dataset_config["num_queries"],
        dataset_config["dimension"],
    )

    if vectors.shape != expected_vector_shape:
        raise ValueError("Unexpected database vector shape")

    if queries.shape != expected_query_shape:
        raise ValueError("Unexpected query shape")

    if vectors.dtype != np.float32:
        raise ValueError("Database vectors must be float32")

    if queries.dtype != np.float32:
        raise ValueError("Queries must be float32")

    if not np.isfinite(vectors).all():
        raise ValueError("Database contains non-finite values")

    if not np.isfinite(queries[tuning_ids]).all():
        raise ValueError("Tuning queries contain non-finite values")

    # Verify that the saved split partitions the query IDs.
    combined_ids = np.concatenate(
        [tuning_ids, evaluation_ids]
    )

    if not np.issubdtype(combined_ids.dtype, np.integer):
        raise ValueError("Query split IDs must be integers")

    np.testing.assert_array_equal(
        np.sort(combined_ids),
        np.arange(len(queries)),
        err_msg="Query split is not a valid partition",
    )

    expected_num_tuning = int(
        len(queries)
        * config["evaluation"]["tuning_fraction"]
    )

    if len(tuning_ids) != expected_num_tuning:
        raise ValueError("Unexpected number of tuning queries")

    expected_filter_ids = {
        f"{prefix}_{round(selectivity * 100):03d}"
        for prefix in ["uncorr", "corr"]
        for selectivity in config["filters"]["selectivities"]
    }

    if set(masks) != expected_filter_ids:
        raise ValueError("Unexpected filter IDs")

    if set(masks) != set(ground_truth_ids):
        raise ValueError("Masks and ground truth do not match")

    for filter_id, mask in masks.items():

        if mask.shape != (len(vectors),):
            raise ValueError(
                f"Invalid mask shape: {filter_id}"
            )

        if mask.dtype != np.bool_:
            raise ValueError(
                f"Non-Boolean mask: {filter_id}"
            )

        if mask.sum() < k:
            raise ValueError(
                f"Insufficient eligible vectors: {filter_id}"
            )

        if ground_truth_ids[filter_id].shape != (
            len(queries),
            k,
        ):
            raise ValueError(
                f"Invalid ground truth shape: {filter_id}"
            )

    print("Experimental artifacts loaded successfully.")
    print(f"Database vectors: {vectors.shape}")
    print(f"Queries: {queries.shape}")
    print(f"Tuning queries: {len(tuning_ids)}")
    print(f"Held-out queries: {len(evaluation_ids)}")
    print(f"Filters: {len(masks)}")
    print(f"Requested neighbors: {k}")
    print(f"FAISS threads: {faiss.omp_get_max_threads()}")

    # --------------------------------------------------
    # 4. Build search strategies
    # --------------------------------------------------

    strategies = {
        "prefilter": PrefilterStrategy(),
        "postfilter": PostfilterStrategy(
            M=postfilter_config["M"],
            ef_construction=postfilter_config[
                "ef_construction"
            ],
            ef_search=postfilter_config["ef_search"],
            candidate_count=postfilter_config[
                "candidate_count"
            ],
        ),
    }

    for strategy_name, strategy in strategies.items():

        print(f"\nBuilding {strategy_name}...")

        strategy.build(vectors)

        print(f"{strategy_name} built successfully.")

    # --------------------------------------------------
    # 5. Warm up search strategies
    # --------------------------------------------------

    num_warmup = benchmark_config["warmup_queries"]

    print("\nWarming up search strategies...")

    warmup_strategies(
        strategies=strategies,
        queries=queries,
        tuning_ids=tuning_ids,
        masks=masks,
        k=k,
        num_warmup=num_warmup,
    )

    print("Warmup complete.")

    # --------------------------------------------------
    # 6. Execute validation searches
    # --------------------------------------------------

    rows = []

    for filter_id, mask in masks.items():

        print(f"\nValidating filter: {filter_id}")

        global_selectivity = float(mask.mean())

        for strategy_name, strategy in strategies.items():

            for query_id in tuning_ids:

                query_id = int(query_id)

                query = queries[query_id]

                expected_ids = ground_truth_ids[
                    filter_id
                ][query_id]

                features = query_features.loc[
                    (query_id, filter_id)
                ]

                # Only the search itself is timed.
                result, latency_ms = timed_search(
                    strategy=strategy,
                    query=query,
                    filter_mask=mask,
                    k=k,
                )

                # All correctness checks occur outside timing.
                try:
                    validate_result(
                        result=result,
                        vectors=vectors,
                        query=query,
                        filter_mask=mask,
                        k=k,
                    )
                except (ValueError, AssertionError) as exc:
                    raise RuntimeError(
                        f"Invalid result: "
                        f"strategy={strategy_name}, "
                        f"filter={filter_id}, "
                        f"query={query_id}"
                    ) from exc

                if (
                    not np.isfinite(latency_ms)
                    or latency_ms <= 0
                ):
                    raise ValueError("Invalid search latency")

                recall = recall_at_k(
                    retrieved_ids=result.ids,
                    ground_truth_ids=expected_ids,
                    k=k,
                )

                failure = is_failure(
                    retrieved_ids=result.ids,
                    k=k,
                )

                # Exact prefiltering must return all k results.
                if strategy_name == "prefilter":

                    if failure:
                        raise RuntimeError(
                            f"Prefilter returned fewer than k results: "
                            f"filter={filter_id}, query={query_id}"
                        )

                    if recall != 1.0:
                        print(
                            f"WARNING: Prefilter recall mismatch: "
                            f"filter={filter_id}, "
                            f"query={query_id}, "
                            f"recall={recall:.3f}"
                        )

                rows.append({
                    "query_id": query_id,
                    "filter_id": filter_id,
                    "strategy": strategy_name,
                    "correlation_type": features[
                        "correlation_type"
                    ],
                    "global_selectivity": global_selectivity,
                    "local_selectivity_exact": float(
                        features["local_selectivity_exact"]
                    ),
                    "k": k,
                    "recall_at_k": recall,
                    "latency_ms": latency_ms,
                    "num_results": len(result.ids),
                    "failure": failure,
                    "candidate_count": (
                        strategy.candidate_count
                        if strategy_name == "postfilter"
                        else None
                    ),
                    "ef_search": (
                        strategy.ef_search
                        if strategy_name == "postfilter"
                        else None
                    ),
                })

            print(
                f"  {strategy_name}: "
                f"{len(tuning_ids)} queries validated"
            )

    # --------------------------------------------------
    # 7. Save raw validation results
    # --------------------------------------------------

    results = pd.DataFrame(rows)

    expected_rows = (
        len(tuning_ids)
        * len(masks)
        * len(strategies)
    )

    if len(results) != expected_rows:
        raise RuntimeError("Unexpected number of result rows")

    if results.duplicated(
        ["query_id", "filter_id", "strategy"]
    ).any():
        raise RuntimeError("Duplicate experimental result rows")

    if set(results["query_id"]) != set(tuning_ids):
        raise RuntimeError("Unexpected queries in validation results")

    raw_dir = ROOT / config["output"]["raw_results"]

    raw_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "strategy_validation.csv"

    results.to_csv(raw_path, index=False)

    # --------------------------------------------------
    # 8. Generate configuration-level summary
    # --------------------------------------------------

    summary = summarize_results(results)

    summary_dir = (
    ROOT
    / config["output"]["summaries"]
    / "validation"
)

    summary_dir.mkdir(parents=True, exist_ok=True)

    summary_path = (
        summary_dir / "strategy_validation_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    # --------------------------------------------------
    # 9. Print validation results
    # --------------------------------------------------

    print("\nStrategy validation summary:")

    display_columns = [
        "strategy",
        "filter_id",
        "num_queries",
        "mean_recall",
        "min_recall",
        "mean_latency_ms",
        "p95_latency_ms",
        "failure_rate",
        "mean_num_results",
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    prefilter_results = results[
        results["strategy"] == "prefilter"
    ]

    prefilter_mismatches = int(
        (prefilter_results["recall_at_k"] != 1.0).sum()
    )

    print("\nValidation checks:")
    print(f"Measured searches: {len(results)}")
    print(f"Configurations: {len(summary)}")
    print("All returned IDs valid: True")
    print("All returned IDs unique: True")
    print("All returned vectors eligible: True")
    print("All returned distances valid: True")
    print("Held-out queries searched: 0")
    print(
        f"Prefilter recall mismatches: "
        f"{prefilter_mismatches}"
    )

    print(f"\nRaw results saved to: {raw_path}")
    print(f"Summary saved to: {summary_path}")

    if prefilter_mismatches == 0:
        print("\nStrategy validation complete.")
    else:
        raise RuntimeError(
            "Prefilter recall mismatches require investigation. "
            "Diagnostic results have been saved."
        )


if __name__ == "__main__":
    main()
