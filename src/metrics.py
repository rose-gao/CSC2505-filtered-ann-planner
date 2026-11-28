
from time import perf_counter_ns
import numpy as np
import pandas as pd

from .strategies.base import SearchResult, SearchStrategy


def _validate_k(k: int) -> None:
    """Validate the requested number of neighbors."""

    if (
        not isinstance(k, (int, np.integer))
        or isinstance(k, (bool, np.bool_))
        or k <= 0
    ):
        raise ValueError("k must be a positive integer")


def recall_at_k(
    retrieved_ids: np.ndarray,
    ground_truth_ids: np.ndarray,
    k: int = 10,
) -> float:
    """Compute recall against exact top-k ground truth."""

    _validate_k(k)

    if retrieved_ids.ndim != 1:
        raise ValueError("Retrieved IDs must be 1D")

    if ground_truth_ids.ndim != 1:
        raise ValueError("Ground truth IDs must be 1D")

    if len(ground_truth_ids) < k:
        raise ValueError(
            "Ground truth must contain at least k IDs"
        )

    retrieved = set(retrieved_ids[:k])
    expected = set(ground_truth_ids[:k])

    return len(retrieved & expected) / k


def is_failure(
    retrieved_ids: np.ndarray,
    k: int = 10,
) -> bool:
    """Determine whether fewer than k results were returned."""

    _validate_k(k)

    if retrieved_ids.ndim != 1:
        raise ValueError("Retrieved IDs must be 1D")

    return len(retrieved_ids) < k


def timed_search(
    strategy: SearchStrategy,
    query: np.ndarray,
    filter_mask: np.ndarray,
    k: int = 10,
) -> tuple[SearchResult, float]:
    """Execute a filtered search and measure latency in ms."""

    start = perf_counter_ns()

    result = strategy.search(
        query,
        filter_mask,
        k=k,
    )

    elapsed_ns = perf_counter_ns() - start

    latency_ms = elapsed_ns / 1_000_000

    return result, latency_ms


# =====================================================
# Experimental result aggregation
# =====================================================

def _validate_measurements(
    results: pd.DataFrame,
) -> None:
    """Validate raw benchmark measurements."""

    required_columns = {
        "strategy",
        "filter_id",
        "parameter_id",
        "query_id",
        "repetition",
        "recall_at_k",
        "latency_ms",
        "num_results",
        "failure",
    }

    missing = required_columns - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing measurement columns: {sorted(missing)}"
        )

    if results.empty:
        raise ValueError("No measurements to summarize")

    key_columns = [
        "strategy",
        "filter_id",
        "parameter_id",
        "query_id",
        "repetition",
    ]

    if results[key_columns].isna().any().any():
        raise ValueError("Missing measurement identifiers")

    if results.duplicated(key_columns).any():
        raise ValueError("Duplicate measurement records")

    for column in ["query_id", "repetition"]:
        values = results[column].to_numpy()

        if (
            not np.issubdtype(values.dtype, np.integer)
            or np.any(values < 0)
        ):
            raise ValueError(
                f"Invalid identifiers: {column}"
            )

    recalls = results["recall_at_k"].to_numpy()

    if (
        not np.isfinite(recalls).all()
        or np.any(recalls < 0)
        or np.any(recalls > 1)
    ):
        raise ValueError("Invalid recall measurements")

    latencies = results["latency_ms"].to_numpy()

    if (
        not np.isfinite(latencies).all()
        or np.any(latencies <= 0)
    ):
        raise ValueError("Invalid latency measurements")

    counts = results["num_results"].to_numpy()

    if (
        not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts < 0)
    ):
        raise ValueError("Invalid result counts")

    if not pd.api.types.is_bool_dtype(
        results["failure"]
    ):
        raise ValueError("Failure indicators must be Boolean")

    if results["failure"].isna().any():
        raise ValueError("Missing failure indicators")


def summarize_query_results(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate repeated searches for each query."""

    _validate_measurements(results)

    group_columns = [
        "strategy",
        "filter_id",
        "parameter_id",
        "query_id",
    ]

    summary = (
        results.groupby(
            group_columns,
            as_index=False,
        )
        .agg(
            num_repetitions=("repetition", "count"),
            mean_recall=("recall_at_k", "mean"),
            min_recall=("recall_at_k", "min"),
            mean_latency_ms=("latency_ms", "mean"),
            median_latency_ms=("latency_ms", "median"),
            std_latency_ms=(
                "latency_ms",
                lambda x: x.std(ddof=0),
            ),
            min_latency_ms=("latency_ms", "min"),
            max_latency_ms=("latency_ms", "max"),
            failure_rate=("failure", "mean"),
            num_failures=("failure", "sum"),
            any_failure=("failure", "any"),
            mean_num_results=("num_results", "mean"),
        )
    )

    return summary


def summarize_configuration_results(
    results: pd.DataFrame,
    target_recall: float = 0.95,
) -> pd.DataFrame:
    """Aggregate measurements for each configuration."""

    _validate_measurements(results)

    if not 0 <= target_recall <= 1:
        raise ValueError(
            "Target recall must be between 0 and 1"
        )

    group_columns = [
        "strategy",
        "filter_id",
        "parameter_id",
    ]

    summary = (
        results.groupby(
            group_columns,
            as_index=False,
        )
        .agg(
            num_queries=("query_id", "nunique"),
            num_searches=("query_id", "count"),
            mean_recall=("recall_at_k", "mean"),
            min_recall=("recall_at_k", "min"),
            mean_latency_ms=("latency_ms", "mean"),
            median_latency_ms=("latency_ms", "median"),
            p95_latency_ms=(
                "latency_ms",
                lambda x: x.quantile(0.95),
            ),
            std_latency_ms=(
                "latency_ms",
                lambda x: x.std(ddof=0),
            ),
            failure_rate=("failure", "mean"),
            num_failures=("failure", "sum"),
            mean_num_results=("num_results", "mean"),
        )
    )

    query_summary = summarize_query_results(results)

    query_statistics = (
        query_summary.groupby(
            group_columns,
            as_index=False,
        )
        .agg(
            num_queries_with_failure=(
                "any_failure", "sum"
            ),
            query_failure_rate=(
                "any_failure", "mean"
            ),
            p95_query_mean_latency_ms=(
                "mean_latency_ms",
                lambda x: x.quantile(0.95),
            ),
        )
    )

    summary = summary.merge(
        query_statistics,
        on=group_columns,
        validate="one_to_one",
    )

    summary["meets_target_recall"] = (
        summary["mean_recall"] >= target_recall
    )

    return summary
