
from unittest.mock import Mock

import numpy as np
import pytest
import pandas as pd

from src.metrics import (
    recall_at_k,
    is_failure,
    timed_search,
    summarize_query_results,
    summarize_configuration_results,
)

from src.strategies.base import SearchResult


def test_perfect_recall():
    ids = np.arange(10)

    assert recall_at_k(ids, ids) == 1.0


def test_partial_recall():
    retrieved = np.array(
        [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
    )

    ground_truth = np.arange(10)

    assert recall_at_k(
        retrieved, ground_truth
    ) == 0.5


def test_zero_recall():
    retrieved = np.arange(10, 20)
    ground_truth = np.arange(10)

    assert recall_at_k(
        retrieved, ground_truth
    ) == 0.0


def test_empty_results():
    retrieved = np.empty(0, dtype=np.int64)
    ground_truth = np.arange(10)

    assert recall_at_k(
        retrieved, ground_truth
    ) == 0.0


def test_insufficient_results():
    retrieved = np.array([0, 1, 2])
    ground_truth = np.arange(10)

    assert recall_at_k(
        retrieved, ground_truth
    ) == 0.3


def test_duplicate_ids():
    retrieved = np.array([0, 0, 0, 1, 1])
    ground_truth = np.arange(10)

    assert recall_at_k(
        retrieved, ground_truth
    ) == 0.2


def test_recall_independent_of_order():
    ground_truth = np.arange(10)
    retrieved = ground_truth[::-1]

    assert recall_at_k(
        retrieved, ground_truth
    ) == 1.0


def test_custom_k():
    retrieved = np.array([0, 1, 5])
    ground_truth = np.array([0, 1, 2])

    assert recall_at_k(
        retrieved, ground_truth, k=3
    ) == pytest.approx(2 / 3)


def test_recall_truncates_to_k():
    retrieved = np.array([3, 4, 5, 0, 1, 2])
    ground_truth = np.array([0, 1, 2])

    assert recall_at_k(
        retrieved, ground_truth, k=3
    ) == 0.0


def test_insufficient_ground_truth():
    retrieved = np.arange(3)
    ground_truth = np.arange(3)

    with pytest.raises(ValueError):
        recall_at_k(
            retrieved, ground_truth, k=10
        )


def test_invalid_retrieved_shape():
    retrieved = np.zeros((2, 5))
    ground_truth = np.arange(10)

    with pytest.raises(ValueError):
        recall_at_k(retrieved, ground_truth)


def test_invalid_ground_truth_shape():
    retrieved = np.arange(10)
    ground_truth = np.zeros((2, 5))

    with pytest.raises(ValueError):
        recall_at_k(retrieved, ground_truth)


@pytest.mark.parametrize(
    "num_results, expected",
    [
        (0, True),
        (3, True),
        (9, True),
        (10, False),
        (11, False),
    ],
)
def test_failure_indicator(num_results, expected):
    retrieved = np.arange(num_results)

    assert is_failure(retrieved) == expected


def test_failure_custom_k():
    retrieved = np.arange(3)

    assert is_failure(retrieved, k=3) is False
    assert is_failure(retrieved, k=4) is True


def test_failure_invalid_shape():
    retrieved = np.zeros((2, 5))

    with pytest.raises(ValueError):
        is_failure(retrieved)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(k):
    ids = np.arange(10)

    with pytest.raises(ValueError):
        recall_at_k(ids, ids, k=k)

    with pytest.raises(ValueError):
        is_failure(ids, k=k)


def test_timed_search(monkeypatch):
    expected_result = SearchResult(
        ids=np.array([0, 1], dtype=np.int64),
        distances=np.array(
            [0.0, 1.0],
            dtype=np.float32,
        ),
    )

    strategy = Mock()
    strategy.search.return_value = expected_result

    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    # Simulate a search taking 2.5 milliseconds.
    clock = Mock(
        side_effect=[
            1_000_000,
            3_500_000,
        ]
    )

    monkeypatch.setattr(
        "src.metrics.perf_counter_ns",
        clock,
    )

    result, latency_ms = timed_search(
        strategy,
        query,
        mask,
        k=2,
    )

    assert result is expected_result
    assert latency_ms == pytest.approx(2.5)

    strategy.search.assert_called_once_with(
        query,
        mask,
        k=2,
    )

    assert clock.call_count == 2


# =====================================================
# Experimental aggregation tests
# =====================================================

@pytest.fixture
def benchmark_measurements():
    """Small dataset with two queries and two repetitions."""

    return pd.DataFrame({
        "strategy": ["postfilter"] * 4,
        "filter_id": ["corr_005"] * 4,
        "parameter_id": ["post_ef128_c100"] * 4,
        "query_id": [0, 0, 1, 1],
        "repetition": [0, 1, 0, 1],
        "recall_at_k": [1.0, 1.0, 0.8, 0.8],
        "latency_ms": [1.0, 3.0, 2.0, 4.0],
        "num_results": [10, 10, 8, 10],
        "failure": [False, False, True, False],
    })


def test_query_summary_count(benchmark_measurements):
    summary = summarize_query_results(
        benchmark_measurements
    )

    assert len(summary) == 2
    assert (summary["num_repetitions"] == 2).all()


def test_query_summary_metrics(benchmark_measurements):
    summary = summarize_query_results(
        benchmark_measurements
    ).set_index("query_id")

    first = summary.loc[0]
    second = summary.loc[1]

    assert first["mean_recall"] == pytest.approx(1.0)
    assert first["mean_latency_ms"] == pytest.approx(2.0)
    assert first["std_latency_ms"] == pytest.approx(1.0)
    assert first["failure_rate"] == pytest.approx(0.0)

    assert second["mean_recall"] == pytest.approx(0.8)
    assert second["mean_latency_ms"] == pytest.approx(3.0)
    assert second["failure_rate"] == pytest.approx(0.5)
    assert second["num_failures"] == 1
    assert bool(second["any_failure"])


def test_configuration_summary_counts(
    benchmark_measurements,
):
    summary = summarize_configuration_results(
        benchmark_measurements
    )

    assert len(summary) == 1

    row = summary.iloc[0]

    assert row["num_queries"] == 2
    assert row["num_searches"] == 4


def test_configuration_summary_metrics(
    benchmark_measurements,
):
    row = summarize_configuration_results(
        benchmark_measurements
    ).iloc[0]

    assert row["mean_recall"] == pytest.approx(0.9)
    assert row["min_recall"] == pytest.approx(0.8)
    assert row["mean_latency_ms"] == pytest.approx(2.5)
    assert row["median_latency_ms"] == pytest.approx(2.5)
    assert row["p95_latency_ms"] == pytest.approx(3.85)
    assert row["std_latency_ms"] == pytest.approx(
        np.sqrt(1.25)
    )
    assert row["mean_num_results"] == pytest.approx(9.5)


def test_configuration_failure_metrics(
    benchmark_measurements,
):
    row = summarize_configuration_results(
        benchmark_measurements
    ).iloc[0]

    assert row["num_failures"] == 1
    assert row["failure_rate"] == pytest.approx(0.25)

    assert row["num_queries_with_failure"] == 1
    assert row["query_failure_rate"] == pytest.approx(0.5)


def test_query_mean_latency_percentile(
    benchmark_measurements,
):
    row = summarize_configuration_results(
        benchmark_measurements
    ).iloc[0]

    assert row[
        "p95_query_mean_latency_ms"
    ] == pytest.approx(2.95)


@pytest.mark.parametrize(
    "target, expected",
    [
        (0.95, False),
        (0.90, True),
        (0.80, True),
    ],
)
def test_target_recall(
    benchmark_measurements,
    target,
    expected,
):
    row = summarize_configuration_results(
        benchmark_measurements,
        target_recall=target,
    ).iloc[0]

    assert bool(row["meets_target_recall"]) == expected


def test_parameter_settings_remain_separate(
    benchmark_measurements,
):
    alternative = benchmark_measurements.copy()

    alternative["parameter_id"] = "post_ef256_c200"
    alternative["recall_at_k"] = 1.0

    combined = pd.concat(
        [benchmark_measurements, alternative],
        ignore_index=True,
    )

    summary = summarize_configuration_results(
        combined
    ).set_index("parameter_id")

    assert len(summary) == 2

    assert summary.loc[
        "post_ef128_c100", "mean_recall"
    ] == pytest.approx(0.9)

    assert summary.loc[
        "post_ef256_c200", "mean_recall"
    ] == pytest.approx(1.0)


def test_single_repetition(benchmark_measurements):
    results = benchmark_measurements[
        benchmark_measurements["repetition"] == 0
    ]

    summary = summarize_query_results(results)

    assert (summary["num_repetitions"] == 1).all()
    assert (summary["std_latency_ms"] == 0).all()


def test_duplicate_measurements(benchmark_measurements):
    duplicated = pd.concat(
        [
            benchmark_measurements,
            benchmark_measurements.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        summarize_query_results(duplicated)


def test_missing_measurement_columns(
    benchmark_measurements,
):
    results = benchmark_measurements.drop(
        columns=["repetition"]
    )

    with pytest.raises(ValueError, match="Missing"):
        summarize_query_results(results)


def test_empty_measurements(benchmark_measurements):
    with pytest.raises(ValueError):
        summarize_query_results(
            benchmark_measurements.iloc[:0]
        )


@pytest.mark.parametrize(
    "column, value",
    [
        ("recall_at_k", -0.1),
        ("recall_at_k", 1.1),
        ("recall_at_k", np.nan),
        ("latency_ms", -1.0),
        ("latency_ms", 0.0),
        ("latency_ms", np.inf),
        ("latency_ms", np.nan),
        ("num_results", -1),
        ("repetition", -1),
        ("query_id", -1),
    ],
)
def test_invalid_measurements(
    benchmark_measurements,
    column,
    value,
):
    results = benchmark_measurements.copy()
    results.loc[0, column] = value

    with pytest.raises(ValueError):
        summarize_configuration_results(results)


@pytest.mark.parametrize("target", [-0.1, 1.1, np.nan])
def test_invalid_target_recall(
    benchmark_measurements,
    target,
):
    with pytest.raises(ValueError):
        summarize_configuration_results(
            benchmark_measurements,
            target_recall=target,
        )
