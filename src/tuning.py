
from itertools import product

import numpy as np
import pandas as pd

from src.benchmark import (
    BenchmarkData,
    resolve_parameters,
    make_parameter_id,
)


def _validate_grid_values(
    values: list,
    name: str,
    minimum: int,
) -> list[int]:
    """Validate and normalize a parameter search grid."""

    if not isinstance(values, list) or not values:
        raise ValueError(f"Empty or invalid grid: {name}")

    for value in values:

        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or value < minimum
        ):
            raise ValueError(
                f"Invalid value in {name}: {value}"
            )

    if len(set(values)) != len(values):
        raise ValueError(
            f"Duplicate values in grid: {name}"
        )

    return sorted(int(value) for value in values)


def generate_parameter_candidates(
    data: BenchmarkData,
    strategy_name: str,
) -> list[dict]:
    """
    Generate parameter overrides for one search strategy.

    Construction parameters remain fixed during the
    initial tuning sweep.
    """

    tuning_config = data.config["tuning"]

    if strategy_name == "prefilter":

        candidates = [{}]

    elif strategy_name == "postfilter":

        config = tuning_config["postfilter"]

        ef_values = _validate_grid_values(
            config["ef_search_values"],
            "postfilter ef_search",
            minimum=data.k,
        )

        candidate_values = _validate_grid_values(
            config["candidate_count_values"],
            "postfilter candidate_count",
            minimum=data.k,
        )

        if max(candidate_values) > len(data.vectors):
            raise ValueError(
                "Candidate count exceeds database size"
            )

        require_ef_ge_candidates = config[
            "require_ef_ge_candidates"
        ]

        if not isinstance(
            require_ef_ge_candidates, bool
        ):
            raise ValueError(
                "require_ef_ge_candidates must be Boolean"
            )

        candidates = []

        for ef_search, candidate_count in product(
            ef_values,
            candidate_values,
        ):

            if (
                require_ef_ge_candidates
                and ef_search < candidate_count
            ):
                continue

            candidates.append({
                "ef_search": ef_search,
                "candidate_count": candidate_count,
            })

    elif strategy_name == "acorn":

        config = tuning_config["acorn"]

        ef_values = _validate_grid_values(
            config["ef_search_values"],
            "acorn ef_search",
            minimum=data.k,
        )

        candidates = [
            {"ef_search": ef_search}
            for ef_search in ef_values
        ]

    else:
        raise ValueError(
            f"Unknown strategy: {strategy_name}"
        )

    if not candidates:
        raise ValueError(
            f"No valid candidates for {strategy_name}"
        )

    # Check that every candidate has a unique identifier.
    parameter_ids = []

    for overrides in candidates:

        parameters = resolve_parameters(
            data,
            strategy_name,
            overrides,
        )

        parameter_ids.append(
            make_parameter_id(
                strategy_name,
                parameters,
            )
        )

    if len(set(parameter_ids)) != len(parameter_ids):
        raise ValueError(
            f"Duplicate parameter settings: {strategy_name}"
        )

    return candidates


# =====================================================
# Recall-constrained parameter selection
# =====================================================

def select_best_parameters(
    summary: pd.DataFrame,
    target_recall: float = 0.95,
) -> pd.DataFrame:
    """
    Select one parameter setting per strategy/filter.

    If the recall target is achievable:
        Minimize mean latency.

    Otherwise:
        Maximize mean recall, then minimize latency.
    """

    required_columns = {
        "strategy",
        "filter_id",
        "parameter_id",
        "mean_recall",
        "mean_latency_ms",
    }

    missing = required_columns - set(summary.columns)

    if missing:
        raise ValueError(
            f"Missing summary columns: {sorted(missing)}"
        )

    if summary.empty:
        raise ValueError("Empty tuning summary")

    if not 0 <= target_recall <= 1:
        raise ValueError("Invalid target recall")

    key_columns = [
        "strategy",
        "filter_id",
        "parameter_id",
    ]

    if summary[key_columns].isna().any().any():
        raise ValueError("Missing configuration identifiers")

    if summary.duplicated(key_columns).any():
        raise ValueError("Duplicate parameter configurations")

    recalls = summary["mean_recall"].to_numpy()
    latencies = summary["mean_latency_ms"].to_numpy()

    if (
        not np.isfinite(recalls).all()
        or np.any(recalls < 0)
        or np.any(recalls > 1)
    ):
        raise ValueError("Invalid mean recall")

    if (
        not np.isfinite(latencies).all()
        or np.any(latencies <= 0)
    ):
        raise ValueError("Invalid mean latency")

    selected_rows = []

    for _, group in summary.groupby(
        ["strategy", "filter_id"],
        sort=True,
    ):

        qualifying = group[
            group["mean_recall"] >= target_recall
        ]

        if not qualifying.empty:

            ranked = qualifying.sort_values(
                by=[
                    "mean_latency_ms",
                    "mean_recall",
                    "parameter_id",
                ],
                ascending=[True, False, True],
            )

            reason = "minimum_latency_at_target"

        else:

            ranked = group.sort_values(
                by=[
                    "mean_recall",
                    "mean_latency_ms",
                    "parameter_id",
                ],
                ascending=[False, True, True],
            )

            reason = "highest_recall_fallback"

        selected = ranked.iloc[0].to_dict()

        selected["meets_target_recall"] = bool(
            selected["mean_recall"] >= target_recall
        )

        selected["selection_reason"] = reason
        selected["num_candidates"] = len(group)

        selected["num_qualifying_candidates"] = len(
            qualifying
        )

        selected_rows.append(selected)

    return pd.DataFrame(selected_rows)


# =====================================================
# Summary metadata
# =====================================================

def attach_configuration_metadata(
    summary: pd.DataFrame,
    measurements: pd.DataFrame,
) -> pd.DataFrame:
    """Attach workload and parameter metadata to summaries."""

    key_columns = [
        "strategy",
        "filter_id",
        "parameter_id",
    ]

    metadata_columns = [
        "split",
        "correlation_type",
        "global_selectivity",
        "k",
        "M",
        "ef_construction",
        "ef_search",
        "candidate_count",
        "gamma",
        "M_beta",
    ]

    metadata = measurements[
        key_columns + metadata_columns
    ].drop_duplicates()

    if metadata.duplicated(key_columns).any():
        raise ValueError(
            "Inconsistent configuration metadata"
        )

    enriched = summary.merge(
        metadata,
        on=key_columns,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if not (enriched["_merge"] == "both").all():
        raise ValueError(
            "Missing configuration metadata"
        )

    return enriched.drop(columns=["_merge"])
