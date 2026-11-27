
from unittest.mock import Mock

import faiss
import numpy as np
import pytest

from src.strategies.base import SearchResult
from src.strategies.postfilter import PostfilterStrategy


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
    strategy = PostfilterStrategy(
        M=4,
        ef_construction=40,
        ef_search=40,
        candidate_count=5,
    )

    strategy.build(vectors)
    return strategy


def test_index_construction(strategy):
    assert isinstance(
        strategy.index,
        faiss.IndexHNSWFlat,
    )

    assert strategy.index.ntotal == 5
    assert strategy.index.d == 2
    assert strategy.num_vectors == 5
    assert strategy.dimension == 2
    assert strategy.index.hnsw.efConstruction == 40
    assert strategy.index.hnsw.efSearch == 40


def test_returns_only_eligible_vectors(strategy):
    query = np.array([0.0, 0.0], dtype=np.float32)

    mask = np.array(
        [False, True, False, True, True],
        dtype=bool,
    )

    result = strategy.search(query, mask, k=2)

    assert 0 < len(result.ids) <= 2
    assert np.all(mask[result.ids])
    assert len(result.ids) == len(result.distances)


def test_valid_unique_ids(strategy):
    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    result = strategy.search(query, mask, k=3)

    assert len(result.ids) == 3
    assert np.all(result.ids >= 0)
    assert np.all(result.ids < 5)
    assert len(np.unique(result.ids)) == len(result.ids)


def test_sorted_distances(strategy):
    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    result = strategy.search(query, mask, k=3)

    assert len(result.distances) == 3
    assert np.all(np.diff(result.distances) >= 0)


def test_returned_distances_are_squared_l2(
    strategy,
    vectors,
):
    query = np.array([0.5, 0.0], dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    result = strategy.search(query, mask, k=3)

    assert len(result.ids) == 3

    differences = vectors[result.ids] - query

    expected = np.sum(
        differences * differences,
        axis=1,
    )

    np.testing.assert_allclose(
        result.distances,
        expected,
    )


def test_filtering_logic(strategy, monkeypatch):
    candidates = SearchResult(
        ids=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        distances=np.array(
            [0, 1, 4, 9, 16],
            dtype=np.float32,
        ),
    )

    mocked_search = Mock(return_value=candidates)

    monkeypatch.setattr(
        strategy,
        "search_candidates",
        mocked_search,
    )

    query = np.zeros(2, dtype=np.float32)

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

    mocked_search.assert_called_once()


def test_insufficient_results(strategy, monkeypatch):
    candidates = SearchResult(
        ids=np.array([0, 1, 2], dtype=np.int64),
        distances=np.array(
            [0, 1, 4],
            dtype=np.float32,
        ),
    )

    mocked_search = Mock(return_value=candidates)

    monkeypatch.setattr(
        strategy,
        "search_candidates",
        mocked_search,
    )

    query = np.zeros(2, dtype=np.float32)

    mask = np.array(
        [False, True, False, False, True],
        dtype=bool,
    )

    result = strategy.search(query, mask, k=3)

    np.testing.assert_array_equal(
        result.ids, [1]
    )

    np.testing.assert_allclose(
        result.distances, [1.0]
    )

    # No adaptive retries or fallback.
    mocked_search.assert_called_once()


def test_empty_filter(strategy):
    query = np.zeros(2, dtype=np.float32)
    mask = np.zeros(5, dtype=bool)

    result = strategy.search(query, mask, k=3)

    assert result.ids.shape == (0,)
    assert result.distances.shape == (0,)
    assert result.ids.dtype == np.int64
    assert result.distances.dtype == np.float32


def test_invalid_candidate_ids(strategy, monkeypatch):
    mocked_index = Mock()

    mocked_index.search.return_value = (
        np.array(
            [[0.0, 1.0, 999.0, 999.0]],
            dtype=np.float32,
        ),
        np.array(
            [[0, 1, -1, 5]],
            dtype=np.int64,
        ),
    )

    monkeypatch.setattr(
        strategy,
        "index",
        mocked_index,
    )

    query = np.zeros(2, dtype=np.float32)

    result = strategy.search_candidates(
        query,
        candidate_count=4,
    )

    np.testing.assert_array_equal(
        result.ids, [0, 1]
    )

    np.testing.assert_allclose(
        result.distances, [0.0, 1.0]
    )


def test_candidate_count_larger_than_database(
    strategy,
    monkeypatch,
):
    mocked_index = Mock()

    mocked_index.search.return_value = (
        np.zeros((1, 5), dtype=np.float32),
        np.arange(5, dtype=np.int64).reshape(1, -1),
    )

    monkeypatch.setattr(
        strategy,
        "index",
        mocked_index,
    )

    query = np.zeros(2, dtype=np.float32)

    result = strategy.search_candidates(
        query,
        candidate_count=100,
    )

    args = mocked_index.search.call_args.args

    assert args[1] == 5
    assert len(result.ids) == 5


def test_update_search_parameters(strategy):
    original_index = strategy.index

    strategy.set_search_parameters(
        ef_search=80,
        candidate_count=4,
    )

    assert strategy.ef_search == 80
    assert strategy.candidate_count == 4
    assert strategy.index.hnsw.efSearch == 80

    # Query-time tuning must not rebuild the index.
    assert strategy.index is original_index


def test_search_before_build():
    strategy = PostfilterStrategy()

    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    with pytest.raises(RuntimeError):
        strategy.search(query, mask)


def test_invalid_query_shape(strategy):
    query = np.zeros(3, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    with pytest.raises(ValueError):
        strategy.search(query, mask, k=3)


def test_invalid_mask_shape(strategy):
    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(4, dtype=bool)

    with pytest.raises(ValueError):
        strategy.search(query, mask, k=3)


def test_non_boolean_mask(strategy):
    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=np.int32)

    with pytest.raises(ValueError):
        strategy.search(query, mask, k=3)


def test_candidate_count_smaller_than_k(strategy):
    strategy.set_search_parameters(
        ef_search=40,
        candidate_count=2,
    )

    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    with pytest.raises(ValueError):
        strategy.search(query, mask, k=3)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(strategy, k):
    query = np.zeros(2, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    with pytest.raises(ValueError):
        strategy.search(query, mask, k=k)


@pytest.mark.parametrize(
    "parameters",
    [
        {"M": 0},
        {"ef_construction": -1},
        {"ef_search": 0},
        {"candidate_count": 0},
        {"candidate_count": 1.5},
        {"ef_search": True},
    ],
)
def test_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        PostfilterStrategy(**parameters)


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
    strategy = PostfilterStrategy()

    with pytest.raises(ValueError):
        strategy.build(vectors)
