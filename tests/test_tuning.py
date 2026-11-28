
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.tuning import (
    generate_parameter_candidates,
    select_best_parameters,
    attach_configuration_metadata,
)

from scripts.tuning.tune_parameters import (
    build_tuning_plan,
    validate_tuning_results,
)


@pytest.fixture
def tuning_data():

    return SimpleNamespace(
        k=10,
        vectors=np.zeros((10000, 1)),
        tuning_ids=np.array([0, 1]),
        evaluation_ids=np.array([2, 3]),
        masks={
            "uncorr_005": None,
            "uncorr_025": None,
            "uncorr_075": None,
            "corr_005": None,
            "corr_025": None,
            "corr_075": None,
        },
        config={
            "strategies": [
                "prefilter",
                "postfilter",
                "acorn",
            ],
            "benchmark": {
                "repetitions": 2,
                "warmup_queries": 1,
            },
            "strategy_parameters": {
                "prefilter": {
                    "backend": "numpy",
                },
                "postfilter": {
                    "M": 32,
                    "ef_construction": 200,
                    "ef_search": 256,
                    "candidate_count": 200,
                },
                "acorn": {
                    "M": 32,
                    "gamma": 12,
                    "M_beta": 32,
                    "ef_search": 256,
                },
            },
            "tuning": {
                "postfilter": {
                    "ef_search_values": [
                        64, 128, 256, 512, 1024
                    ],
                    "candidate_count_values": [
                        50, 100, 200, 500, 1000
                    ],
                    "require_ef_ge_candidates": True,
                },
                "acorn": {
                    "ef_search_values": [
                        32, 64, 128, 256, 512, 1024
                    ],
                },
            },
        },
    )


def test_prefilter_candidates(tuning_data):

    candidates = generate_parameter_candidates(
        tuning_data,
        "prefilter",
    )

    assert candidates == [{}]


def test_postfilter_candidate_count(tuning_data):

    candidates = generate_parameter_candidates(
        tuning_data,
        "postfilter",
    )

    assert len(candidates) == 15


def test_postfilter_candidate_constraint(tuning_data):

    candidates = generate_parameter_candidates(
        tuning_data,
        "postfilter",
    )

    assert all(
        candidate["ef_search"]
        >= candidate["candidate_count"]
        for candidate in candidates
    )


def test_postfilter_unrestricted_grid(tuning_data):

    tuning_data.config["tuning"]["postfilter"][
        "require_ef_ge_candidates"
    ] = False

    candidates = generate_parameter_candidates(
        tuning_data,
        "postfilter",
    )

    assert len(candidates) == 25


def test_acorn_candidates(tuning_data):

    candidates = generate_parameter_candidates(
        tuning_data,
        "acorn",
    )

    assert candidates == [
        {"ef_search": value}
        for value in [32, 64, 128, 256, 512, 1024]
    ]


def test_default_parameters_included(tuning_data):

    postfilter = generate_parameter_candidates(
        tuning_data,
        "postfilter",
    )

    acorn = generate_parameter_candidates(
        tuning_data,
        "acorn",
    )

    assert {
        "ef_search": 256,
        "candidate_count": 200,
    } in postfilter

    assert {"ef_search": 256} in acorn


@pytest.mark.parametrize(
    "values",
    [
        [],
        [0],
        [-1],
        [5],
        [True],
        [32.5],
        [32, 32],
    ],
)
def test_invalid_acorn_grid(tuning_data, values):

    tuning_data.config["tuning"]["acorn"][
        "ef_search_values"
    ] = values

    with pytest.raises(ValueError):

        generate_parameter_candidates(
            tuning_data,
            "acorn",
        )


def test_candidate_count_exceeds_database(tuning_data):

    tuning_data.config["tuning"]["postfilter"][
        "candidate_count_values"
    ] = [20000]

    with pytest.raises(ValueError):

        generate_parameter_candidates(
            tuning_data,
            "postfilter",
        )


def test_no_valid_candidates(tuning_data):

    config = tuning_data.config["tuning"]["postfilter"]

    config["ef_search_values"] = [64]
    config["candidate_count_values"] = [1000]

    with pytest.raises(ValueError):

        generate_parameter_candidates(
            tuning_data,
            "postfilter",
        )


def test_unknown_strategy(tuning_data):

    with pytest.raises(ValueError):

        generate_parameter_candidates(
            tuning_data,
            "unknown",
        )


def test_complete_tuning_plan(tuning_data):

    plan = build_tuning_plan(tuning_data)

    assert len(plan) == 132

    assert sum(
        item["strategy"] == "prefilter"
        for item in plan
    ) == 6

    assert sum(
        item["strategy"] == "postfilter"
        for item in plan
    ) == 90

    assert sum(
        item["strategy"] == "acorn"
        for item in plan
    ) == 36


# =====================================================
# Parameter selection tests
# =====================================================

@pytest.fixture
def tuning_summary():

    return pd.DataFrame({
        "strategy": ["postfilter"] * 4,
        "filter_id": ["corr_005"] * 4,
        "parameter_id": ["A", "B", "C", "D"],
        "mean_recall": [0.85, 0.94, 0.96, 1.0],
        "mean_latency_ms": [0.1, 0.2, 0.3, 0.5],
    })


def test_select_fastest_qualifying(tuning_summary):

    selected = select_best_parameters(
        tuning_summary,
        target_recall=0.95,
    ).iloc[0]

    assert selected["parameter_id"] == "C"

    assert bool(selected["meets_target_recall"])

    assert (
        selected["selection_reason"]
        == "minimum_latency_at_target"
    )

    assert selected["num_candidates"] == 4
    assert selected["num_qualifying_candidates"] == 2


def test_select_highest_recall_fallback(tuning_summary):

    tuning_summary["mean_recall"] = [
        0.70, 0.80, 0.90, 0.92
    ]

    selected = select_best_parameters(
        tuning_summary,
        target_recall=0.95,
    ).iloc[0]

    assert selected["parameter_id"] == "D"

    assert not bool(selected["meets_target_recall"])

    assert (
        selected["selection_reason"]
        == "highest_recall_fallback"
    )


def test_recall_exactly_at_target(tuning_summary):

    tuning_summary.loc[2, "mean_recall"] = 0.95

    selected = select_best_parameters(
        tuning_summary,
        target_recall=0.95,
    ).iloc[0]

    assert selected["parameter_id"] == "C"


def test_qualifying_latency_tie(tuning_summary):

    tuning_summary.loc[3, "mean_latency_ms"] = 0.3

    selected = select_best_parameters(
        tuning_summary
    ).iloc[0]

    # Equal latency: prefer higher recall.
    assert selected["parameter_id"] == "D"


def test_fallback_recall_tie(tuning_summary):

    tuning_summary["mean_recall"] = [
        0.7, 0.8, 0.9, 0.9
    ]

    selected = select_best_parameters(
        tuning_summary
    ).iloc[0]

    # Equal recall: prefer lower latency.
    assert selected["parameter_id"] == "C"


def test_deterministic_parameter_id_tie(tuning_summary):

    tuning_summary.loc[3, "mean_recall"] = 0.96
    tuning_summary.loc[3, "mean_latency_ms"] = 0.3

    selected = select_best_parameters(
        tuning_summary.sample(frac=1, random_state=42)
    ).iloc[0]

    assert selected["parameter_id"] == "C"


def test_selection_per_filter(tuning_summary):

    alternative = tuning_summary.copy()

    alternative["filter_id"] = "uncorr_005"
    alternative["mean_recall"] = 1.0

    combined = pd.concat(
        [tuning_summary, alternative],
        ignore_index=True,
    )

    selected = select_best_parameters(
        combined
    ).set_index("filter_id")

    assert len(selected) == 2

    assert selected.loc[
        "corr_005", "parameter_id"
    ] == "C"

    assert selected.loc[
        "uncorr_005", "parameter_id"
    ] == "A"


def test_selection_per_strategy(tuning_summary):

    alternative = tuning_summary.copy()

    alternative["strategy"] = "acorn"
    alternative["mean_recall"] = 1.0

    combined = pd.concat(
        [tuning_summary, alternative],
        ignore_index=True,
    )

    selected = select_best_parameters(
        combined
    ).set_index("strategy")

    assert len(selected) == 2

    assert selected.loc[
        "postfilter", "parameter_id"
    ] == "C"

    assert selected.loc[
        "acorn", "parameter_id"
    ] == "A"


def test_duplicate_configurations(tuning_summary):

    duplicated = pd.concat(
        [tuning_summary, tuning_summary.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        select_best_parameters(duplicated)


def test_empty_summary(tuning_summary):

    with pytest.raises(ValueError):

        select_best_parameters(
            tuning_summary.iloc[:0]
        )


def test_missing_summary_column(tuning_summary):

    with pytest.raises(ValueError):

        select_best_parameters(
            tuning_summary.drop(
                columns=["mean_recall"]
            )
        )


@pytest.mark.parametrize(
    "column, value",
    [
        ("mean_recall", -0.1),
        ("mean_recall", 1.1),
        ("mean_recall", np.nan),
        ("mean_latency_ms", 0.0),
        ("mean_latency_ms", -1.0),
        ("mean_latency_ms", np.inf),
    ],
)
def test_invalid_summary_metrics(
    tuning_summary,
    column,
    value,
):

    tuning_summary.loc[0, column] = value

    with pytest.raises(ValueError):

        select_best_parameters(tuning_summary)


@pytest.mark.parametrize(
    "target",
    [-0.1, 1.1, np.nan],
)
def test_invalid_target(tuning_summary, target):

    with pytest.raises(ValueError):

        select_best_parameters(
            tuning_summary,
            target_recall=target,
        )


# =====================================================
# Metadata and experimental coverage tests
# =====================================================

@pytest.fixture
def metadata_measurements():

    return pd.DataFrame({
        "strategy": ["acorn"] * 2,
        "filter_id": ["corr_005"] * 2,
        "parameter_id": ["A"] * 2,
        "split": ["tuning"] * 2,
        "correlation_type": ["correlated"] * 2,
        "global_selectivity": [0.05] * 2,
        "k": [10] * 2,
        "M": [32] * 2,
        "ef_construction": [384] * 2,
        "ef_search": [256] * 2,
        "candidate_count": [None] * 2,
        "gamma": [12] * 2,
        "M_beta": [32] * 2,
    })


def test_attach_metadata(metadata_measurements):

    summary = pd.DataFrame({
        "strategy": ["acorn"],
        "filter_id": ["corr_005"],
        "parameter_id": ["A"],
        "mean_recall": [0.95],
    })

    enriched = attach_configuration_metadata(
        summary,
        metadata_measurements,
    )

    assert len(enriched) == 1
    assert enriched.iloc[0]["gamma"] == 12
    assert enriched.iloc[0]["ef_search"] == 256
    assert enriched.iloc[0]["mean_recall"] == 0.95


def test_inconsistent_metadata(metadata_measurements):

    metadata_measurements.loc[1, "gamma"] = 8

    summary = metadata_measurements[
        ["strategy", "filter_id", "parameter_id"]
    ].iloc[:1]

    with pytest.raises(ValueError):

        attach_configuration_metadata(
            summary,
            metadata_measurements,
        )


def test_missing_metadata(metadata_measurements):

    summary = pd.DataFrame({
        "strategy": ["acorn"],
        "filter_id": ["corr_005"],
        "parameter_id": ["unknown"],
    })

    with pytest.raises(ValueError):

        attach_configuration_metadata(
            summary,
            metadata_measurements,
        )


@pytest.fixture
def coverage_example():

    plan = [{
        "strategy": "prefilter",
        "filter_id": "corr_005",
        "parameter_id": "prefilter_exact",
        "overrides": {},
    }]

    results = pd.DataFrame({
        "strategy": ["prefilter"] * 4,
        "filter_id": ["corr_005"] * 4,
        "parameter_id": ["prefilter_exact"] * 4,
        "split": ["tuning"] * 4,
        "query_id": [0, 1, 0, 1],
        "repetition": [0, 0, 1, 1],
    })

    return plan, results


def test_complete_tuning_coverage(
    tuning_data,
    coverage_example,
):

    plan, results = coverage_example

    validate_tuning_results(
        tuning_data,
        plan,
        results,
    )


def test_held_out_query_rejected(
    tuning_data,
    coverage_example,
):

    plan, results = coverage_example

    results.loc[0, "query_id"] = 2

    with pytest.raises(RuntimeError):

        validate_tuning_results(
            tuning_data,
            plan,
            results,
        )


def test_missing_tuning_measurement(
    tuning_data,
    coverage_example,
):

    plan, results = coverage_example

    with pytest.raises(RuntimeError):

        validate_tuning_results(
            tuning_data,
            plan,
            results.iloc[:3],
        )


def test_duplicate_tuning_measurement(
    tuning_data,
    coverage_example,
):

    plan, results = coverage_example

    results.loc[2, "repetition"] = 0

    with pytest.raises(RuntimeError):

        validate_tuning_results(
            tuning_data,
            plan,
            results,
        )


def test_unexpected_parameter_setting(
    tuning_data,
    coverage_example,
):

    plan, results = coverage_example

    results.loc[0, "parameter_id"] = "unknown"

    with pytest.raises(RuntimeError):

        validate_tuning_results(
            tuning_data,
            plan,
            results,
        )


def test_wrong_split(
    tuning_data,
    coverage_example,
):

    plan, results = coverage_example

    results.loc[0, "split"] = "evaluation"

    with pytest.raises(RuntimeError):

        validate_tuning_results(
            tuning_data,
            plan,
            results,
        )
