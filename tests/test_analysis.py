
import numpy as np
import pandas as pd
import pytest

from scripts.analyze_experiments import (
    FILTER_IDS,
    STRATEGIES,
    select_workload_winners,
    build_threshold_sensitivity,
    summarize_threshold_sensitivity,
    build_aggregate_comparison,
    build_generalization_table,
    build_local_selectivity_analysis,
)


@pytest.fixture
def summary():

    rows = []

    values = {
        "prefilter": (1.00, 1.0),
        "postfilter": (0.99, 0.2),
        "acorn": (0.96, 0.1),
    }

    for filter_id in FILTER_IDS:

        for strategy in STRATEGIES:

            recall, latency = values[strategy]

            rows.append({
                "strategy": strategy,
                "filter_id": filter_id,
                "parameter_id": f"{strategy}_test",
                "mean_recall": recall,
                "mean_latency_ms": latency,
                "failure_rate": 0.0,
                "meets_target_recall": recall >= 0.95,
            })

    return pd.DataFrame(rows)


@pytest.fixture
def frozen(summary):

    configurations = {
        strategy: {}
        for strategy in STRATEGIES
    }

    for row in summary.itertuples():

        configurations[row.strategy][row.filter_id] = {
            "parameter_id": row.parameter_id,
            "tuning_mean_recall": row.mean_recall,
            "tuning_mean_latency_ms": row.mean_latency_ms,
            "tuning_failure_rate": row.failure_rate,
            "meets_target_recall": row.meets_target_recall,
        }

    return {
        "target_recall": 0.95,
        "configurations": configurations,
    }


@pytest.mark.parametrize(
    "target,expected",
    [
        (0.95, "acorn"),
        (0.96, "acorn"),
        (0.98, "postfilter"),
        (0.99, "postfilter"),
        (1.00, "prefilter"),
    ],
)
def test_select_workload_winners(
    summary,
    target,
    expected,
):

    winners = select_workload_winners(
        summary,
        target,
    )

    assert len(winners) == 6

    assert set(winners["strategy"]) == {
        expected
    }


def test_reject_no_qualifying_strategy(summary):

    summary["mean_recall"] = 0.5

    with pytest.raises(ValueError):

        select_workload_winners(
            summary,
            0.95,
        )


def test_reject_invalid_target(summary):

    with pytest.raises(ValueError):

        select_workload_winners(
            summary,
            1.1,
        )


def test_latency_tie_break(summary):

    summary.loc[
        summary["strategy"] == "acorn",
        "mean_latency_ms",
    ] = 0.2

    winners = select_workload_winners(
        summary,
        0.95,
    )

    assert set(winners["strategy"]) == {
        "postfilter"
    }


def test_threshold_sensitivity(summary):

    sensitivity = build_threshold_sensitivity(
        summary
    )

    assert len(sensitivity) == 24

    counts = summarize_threshold_sensitivity(
        sensitivity
    )

    assert len(counts) == 4

    total_wins = (
        counts["prefilter_wins"]
        + counts["postfilter_wins"]
        + counts["acorn_wins"]
    )

    assert (total_wins == 6).all()


def test_aggregate_comparison(summary, frozen):

    comparison, tuning_winners = (
        build_aggregate_comparison(
            summary,
            frozen,
        )
    )

    assert len(comparison) == 5
    assert len(tuning_winners) == 6

    acorn = comparison[
        comparison["policy"] == "Always ACORN"
    ].iloc[0]

    assert acorn["mean_recall"] == pytest.approx(
        0.96
    )

    assert acorn["speedup_vs_prefilter"] == (
        pytest.approx(10.0)
    )


def test_tuning_rule_does_not_use_evaluation(
    summary,
    frozen,
):

    summary.loc[
        summary["strategy"] == "acorn",
        "mean_recall",
    ] = 0.5

    comparison, tuning_winners = (
        build_aggregate_comparison(
            summary,
            frozen,
        )
    )

    assert set(tuning_winners["strategy"]) == {
        "acorn"
    }

    tuning_rule = comparison[
        comparison["policy"] == "Tuning-derived rule"
    ].iloc[0]

    assert tuning_rule["mean_recall"] == (
        pytest.approx(0.5)
    )

    assert not tuning_rule[
        "meets_aggregate_target"
    ]


def test_generalization_table(summary, frozen):

    table = build_generalization_table(
        summary,
        frozen,
    )

    assert len(table) == 18

    assert np.allclose(
        table["recall_change_pp"],
        0,
    )

    assert np.allclose(
        table["latency_change_percent"],
        0,
    )


def test_constant_recall_correlation():

    rows = []

    for strategy in STRATEGIES:

        for filter_id in FILTER_IDS:

            for query_id in range(3):

                rows.append({
                    "strategy": strategy,
                    "filter_id": filter_id,
                    "query_id": query_id,
                    "local_selectivity_exact": (
                        query_id / 10
                    ),
                    "mean_recall": 1.0,
                    "mean_latency_ms": 0.1,
                    "any_failure": False,
                })

    queries = pd.DataFrame(rows)

    analysis = build_local_selectivity_analysis(
        queries
    )

    assert len(analysis) == 18

    assert analysis[
        "pearson_local_recall"
    ].isna().all()

    assert (
        analysis["num_perfect_recall_queries"]
        == 3
    ).all()
