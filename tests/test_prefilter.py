import numpy as np
import pytest

from src.strategies.prefilter import PrefilterStrategy


@pytest.fixture
def vectors():
    return np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [4.0, 0.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def strategy(vectors):
    strategy = PrefilterStrategy()
    strategy.build(vectors)
    return strategy


def test_correct_filtered_neighbors(strategy):
    query = np.array([0.0, 0.0], dtype=np.float32)

    mask = np.array(
        [False, True, False, True, True],
        dtype=bool,
    )

    result = strategy.search(query, mask, k=2)

    np.testing.assert_array_equal(
        result.ids, [1, 3]
    )

    np.testing.assert_allclose(
        result.distances, [1.0, 9.0]
    )


def test_all_vectors_eligible(strategy):
    query = np.array([2.0, 0.0], dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    result = strategy.search(query, mask, k=3)

    np.testing.assert_array_equal(
        result.ids, [2, 1, 3]
    )

    np.testing.assert_allclose(
        result.distances, [0.0, 1.0, 1.0]
    )


def test_empty_filter(strategy):
    query = np.array([0.0, 0.0], dtype=np.float32)
    mask = np.zeros(5, dtype=bool)

    result = strategy.search(query, mask, k=3)

    assert result.ids.shape == (0,)
    assert result.distances.shape == (0,)
    assert result.ids.dtype == np.int64
    assert result.distances.dtype == np.float32


def test_insufficient_eligible_vectors(strategy):
    query = np.array([0.0, 0.0], dtype=np.float32)

    mask = np.array(
        [False, True, False, True, False],
        dtype=bool,
    )

    result = strategy.search(query, mask, k=10)

    np.testing.assert_array_equal(
        result.ids, [1, 3]
    )

    np.testing.assert_allclose(
        result.distances, [1.0, 9.0]
    )


def test_distance_ties():
    vectors = np.array(
        [
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    strategy = PrefilterStrategy()
    strategy.build(vectors)

    query = np.array([0.0, 0.0], dtype=np.float32)
    mask = np.ones(4, dtype=bool)

    result = strategy.search(query, mask, k=2)

    np.testing.assert_array_equal(
        result.ids, [0, 1]
    )

    np.testing.assert_allclose(
        result.distances, [1.0, 1.0]
    )


def test_search_before_build():
    strategy = PrefilterStrategy()

    query = np.array([0.0, 0.0], dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    with pytest.raises(RuntimeError):
        strategy.search(query, mask)


def test_invalid_query_shape(strategy):
    query = np.zeros(3, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    with pytest.raises(ValueError):
        strategy.search(query, mask)


def test_invalid_mask_shape(strategy):
    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(4, dtype=bool)

    with pytest.raises(ValueError):
        strategy.search(query, mask)


def test_non_boolean_mask(strategy):
    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=np.int32)

    with pytest.raises(ValueError):
        strategy.search(query, mask)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(strategy, k):
    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    with pytest.raises(ValueError):
        strategy.search(query, mask, k=k)


@pytest.mark.parametrize(
    "vectors",
    [
        np.zeros(5),
        np.empty((0, 2)),
        np.empty((5, 0)),
        np.array([[np.nan, 0.0]]),
        np.array([[np.inf, 0.0]]),
    ],
)
def test_invalid_database(vectors):
    strategy = PrefilterStrategy()

    with pytest.raises(ValueError):
        strategy.build(vectors)