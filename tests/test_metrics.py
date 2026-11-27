
from unittest.mock import Mock

import numpy as np
import pytest

from src.metrics import (
    recall_at_k,
    is_failure,
    timed_search,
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
