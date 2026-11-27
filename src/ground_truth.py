
from pathlib import Path

import numpy as np
import pandas as pd


def squared_l2_distances(
    vectors: np.ndarray,
    query: np.ndarray,
) -> np.ndarray:
    """Compute exact squared L2 distances to a query."""

    differences = vectors.astype(np.float64) - query

    return np.sum(
        differences * differences,
        axis=1,
    )


def compute_ground_truth(
    vectors: np.ndarray,
    queries: np.ndarray,
    masks: dict[str, np.ndarray],
    k: int = 10,
    neighborhood_size: int = 100,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    pd.DataFrame,
]:
    """Compute filtered ground truth and local selectivity."""

    if vectors.ndim != 2 or queries.ndim != 2:
        raise ValueError("Vectors and queries must be 2D")

    if vectors.shape[1] != queries.shape[1]:
        raise ValueError("Vector dimensions must match")

    num_vectors = len(vectors)
    num_queries = len(queries)

    if not 1 <= k <= num_vectors:
        raise ValueError("Invalid k")

    if not 1 <= neighborhood_size <= num_vectors:
        raise ValueError("Invalid neighborhood size")

    for filter_id, mask in masks.items():

        if mask.shape != (num_vectors,):
            raise ValueError(f"Invalid mask: {filter_id}")

        if mask.dtype != np.bool_:
            raise ValueError(f"Non-Boolean mask: {filter_id}")

        if mask.sum() < k:
            raise ValueError(
                f"Insufficient eligible vectors: {filter_id}"
            )

    ground_truth_ids = {
        filter_id: np.empty(
            (num_queries, k),
            dtype=np.int64,
        )
        for filter_id in masks
    }

    ground_truth_distances = {
        filter_id: np.empty(
            (num_queries, k),
            dtype=np.float64,
        )
        for filter_id in masks
    }

    local_neighbors = np.empty(
        (num_queries, neighborhood_size),
        dtype=np.int64,
    )

    feature_rows = []

    global_selectivities = {
        filter_id: float(mask.mean())
        for filter_id, mask in masks.items()
    }

    for query_id, query in enumerate(queries):

        distances = squared_l2_distances(
            vectors, query
        )

        # Stable sorting breaks distance ties by vector ID.
        sorted_ids = np.argsort(
            distances,
            kind="stable",
        )

        neighborhood = sorted_ids[:neighborhood_size]

        local_neighbors[query_id] = neighborhood

        for filter_id, mask in masks.items():

            # Preserve distance ordering while filtering.
            eligible_ids = sorted_ids[mask[sorted_ids]]

            top_k = eligible_ids[:k]

            ground_truth_ids[filter_id][query_id] = top_k

            ground_truth_distances[filter_id][query_id] = (
                distances[top_k]
            )

            local_selectivity = float(
                mask[neighborhood].mean()
            )

            prefix, suffix = filter_id.split("_")

            correlation_type = {
                "uncorr": "uncorrelated",
                "corr": "correlated",
            }[prefix]

            feature_rows.append({
                "query_id": query_id,
                "filter_id": filter_id,
                "correlation_type": correlation_type,
                "target_selectivity": int(suffix) / 100,
                "global_selectivity": (
                    global_selectivities[filter_id]
                ),
                "local_selectivity_exact": local_selectivity,
            })

    query_features = pd.DataFrame(feature_rows)

    return (
        ground_truth_ids,
        ground_truth_distances,
        local_neighbors,
        query_features,
    )


def prepare_ground_truth(
    vectors: np.ndarray,
    queries: np.ndarray,
    masks: dict[str, np.ndarray],
    output_dir: str | Path,
    k: int = 10,
    neighborhood_size: int = 100,
):
    """Compute and save all ground-truth artifacts."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        ground_truth_ids,
        ground_truth_distances,
        local_neighbors,
        query_features,
    ) = compute_ground_truth(
        vectors=vectors,
        queries=queries,
        masks=masks,
        k=k,
        neighborhood_size=neighborhood_size,
    )

    np.savez(
        output_dir / "ground_truth_ids.npz",
        **ground_truth_ids,
    )

    np.savez(
        output_dir / "ground_truth_distances.npz",
        **ground_truth_distances,
    )

    np.save(
        output_dir / "local_neighbors.npy",
        local_neighbors,
    )

    query_features.to_csv(
        output_dir / "query_features.csv",
        index=False,
    )

    return (
        ground_truth_ids,
        ground_truth_distances,
        local_neighbors,
        query_features,
    )


def save_workload_summary(
    query_features: pd.DataFrame,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Summarize local selectivity by filter."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = (
        query_features.groupby(
            [
                "filter_id",
                "correlation_type",
                "target_selectivity",
                "global_selectivity",
            ],
            as_index=False,
        )
        .agg(
            num_queries=("query_id", "count"),
            local_mean=("local_selectivity_exact", "mean"),
            local_std=("local_selectivity_exact", "std"),
            local_min=("local_selectivity_exact", "min"),
            local_median=("local_selectivity_exact", "median"),
            local_max=("local_selectivity_exact", "max"),
            zero_local_queries=(
                "local_selectivity_exact",
                lambda x: (x == 0).sum(),
            ),
        )
    )

    summary["zero_local_fraction"] = (
        summary["zero_local_queries"]
        / summary["num_queries"]
    )

    summary.to_csv(
        output_dir / "workload_summary.csv",
        index=False,
    )

    return summary
