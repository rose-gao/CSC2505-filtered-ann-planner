from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies.base import SearchResult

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