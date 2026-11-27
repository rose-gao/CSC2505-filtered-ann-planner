
from time import perf_counter_ns

import numpy as np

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
