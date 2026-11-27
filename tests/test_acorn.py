
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.strategies.acorn import (
    ACORNStrategy,
    TimedSearchResult,
)
from src.strategies.base import SearchResult


ROOT = Path(__file__).resolve().parents[1]

EXE = (
    ROOT
    / "third_party"
    / "acorn"
    / "build"
    / "acorn_benchmark.exe"
)


@pytest.fixture
def synthetic_data():
    """Small dataset with analytically known distances."""

    N = 100
    d = 4

    vectors = np.zeros(
        (N, d),
        dtype=np.float32,
    )

    vectors[:, 0] = np.arange(N)

    metadata = (
        np.arange(N) % 2
    ).astype(np.int32)

    query = np.zeros(
        d,
        dtype=np.float32,
    )

    mask = metadata == 1

    return vectors, metadata, query, mask


@pytest.fixture
def strategy(synthetic_data):
    vectors, metadata, _, _ = synthetic_data

    strategy = ACORNStrategy(
        metadata=metadata,
        M=16,
        gamma=4,
        M_beta=16,
        ef_search=100,
    )

    strategy.build(vectors)

    return strategy


# =====================================================
# Initialization tests
# =====================================================

def test_valid_initialization(synthetic_data):
    _, metadata, _, _ = synthetic_data

    strategy = ACORNStrategy(
        metadata=metadata,
        M=16,
        gamma=4,
        M_beta=16,
        ef_search=100,
    )

    assert strategy.M == 16
    assert strategy.gamma == 4
    assert strategy.M_beta == 16
    assert strategy.ef_search == 100
    assert strategy.metadata.dtype == np.int32
    assert strategy.vectors is None


@pytest.mark.parametrize(
    "parameters",
    [
        {"M": 0},
        {"M": 1},
        {"M": -1},
        {"M": 2.5},
        {"M": True},
        {"gamma": 0},
        {"gamma": -1},
        {"M_beta": 0},
        {"M_beta": 100000},
        {"ef_search": 0},
        {"ef_search": -1},
        {"timeout_seconds": 0},
        {"M": 2**30, "gamma": 4},
    ],
)
def test_invalid_parameters(
    synthetic_data,
    parameters,
):
    _, metadata, _, _ = synthetic_data

    with pytest.raises(ValueError):
        ACORNStrategy(
            metadata=metadata,
            **parameters,
        )


@pytest.mark.parametrize(
    "metadata",
    [
        np.array([], dtype=np.int32),
        np.zeros((10, 2), dtype=np.int32),
        np.array([1.5, 2.5]),
        np.array([True, False]),
        np.array([2**31], dtype=np.int64),
        np.array([-2**31 - 1], dtype=np.int64),
    ],
)
def test_invalid_metadata(metadata):

    with pytest.raises(ValueError):
        ACORNStrategy(metadata=metadata)


def test_metadata_is_copied(synthetic_data):
    _, metadata, _, _ = synthetic_data

    original = metadata.copy()

    strategy = ACORNStrategy(metadata=metadata)

    metadata[:] = 99

    np.testing.assert_array_equal(
        strategy.metadata,
        original,
    )


# =====================================================
# Database preparation tests
# =====================================================

def test_build_valid_database(
    strategy,
    synthetic_data,
):
    vectors, _, _, _ = synthetic_data

    assert strategy.num_vectors == 100
    assert strategy.dimension == 4

    assert strategy.vectors.dtype == np.float32
    assert strategy.vectors.flags.c_contiguous

    np.testing.assert_array_equal(
        strategy.vectors,
        vectors,
    )


@pytest.mark.parametrize(
    "vectors",
    [
        np.zeros(100),
        np.zeros((100, 4, 2)),
        np.zeros((0, 4)),
        np.zeros((100, 0)),
        np.zeros((99, 4)),
        np.full((100, 4), np.nan),
        np.full((100, 4), np.inf),
    ],
)
def test_invalid_database(strategy, vectors):

    with pytest.raises(ValueError):
        strategy.build(vectors)


def test_database_is_copied(
    strategy,
    synthetic_data,
):
    vectors, _, _, _ = synthetic_data

    original = vectors.copy()

    strategy.build(vectors)

    vectors[:] = -100

    np.testing.assert_array_equal(
        strategy.vectors,
        original,
    )


def test_database_converted_to_float32(
    strategy,
    synthetic_data,
):
    vectors, _, _, _ = synthetic_data

    strategy.build(
        vectors.astype(np.float64)
    )

    assert strategy.vectors.dtype == np.float32


# =====================================================
# Search input validation
# =====================================================

def test_search_before_build(synthetic_data):
    _, metadata, query, mask = synthetic_data

    strategy = ACORNStrategy(metadata=metadata)

    with pytest.raises(RuntimeError):
        strategy.search_batch(
            queries=query[None, :],
            filter_masks=mask[None, :],
        )


@pytest.mark.parametrize(
    "queries",
    [
        np.zeros(4),
        np.zeros((1, 3)),
        np.zeros((0, 4)),
        np.full((1, 4), np.nan),
        np.full((1, 4), np.inf),
    ],
)
def test_invalid_queries(
    strategy,
    synthetic_data,
    queries,
):
    _, _, _, mask = synthetic_data

    with pytest.raises(ValueError):
        strategy.search_batch(
            queries=queries,
            filter_masks=mask[None, :],
        )


@pytest.mark.parametrize(
    "masks",
    [
        np.ones(100, dtype=bool),
        np.ones((1, 99), dtype=bool),
        np.ones((2, 100), dtype=bool),
        np.ones((1, 100), dtype=np.int32),
        np.ones((1, 100), dtype=np.float32),
    ],
)
def test_invalid_masks(
    strategy,
    synthetic_data,
    masks,
):
    _, _, query, _ = synthetic_data

    with pytest.raises(ValueError):
        strategy.search_batch(
            queries=query[None, :],
            filter_masks=masks,
        )


@pytest.mark.parametrize(
    "parameters",
    [
        {"k": 0},
        {"k": -1},
        {"k": True},
        {"k": 1.5},
        {"k": 101},
        {"repetitions": 0},
        {"repetitions": -1},
        {"warmup_queries": -1},
    ],
)
def test_invalid_search_parameters(
    strategy,
    synthetic_data,
    parameters,
):
    _, _, query, mask = synthetic_data

    with pytest.raises(ValueError):
        strategy.search_batch(
            queries=query[None, :],
            filter_masks=mask[None, :],
            **parameters,
        )


def test_ef_search_smaller_than_k(
    strategy,
    synthetic_data,
):
    _, _, query, mask = synthetic_data

    strategy.set_search_parameters(
        ef_search=4
    )

    with pytest.raises(ValueError):
        strategy.search_batch(
            queries=query[None, :],
            filter_masks=mask[None, :],
            k=5,
        )


def test_update_search_parameters(strategy):

    strategy.set_search_parameters(
        ef_search=200
    )

    assert strategy.ef_search == 200


@pytest.mark.parametrize(
    "ef_search",
    [0, -1, True, 1.5],
)
def test_invalid_parameter_update(
    strategy,
    ef_search,
):
    with pytest.raises(ValueError):
        strategy.set_search_parameters(
            ef_search=ef_search
        )


def test_missing_executable(
    strategy,
    synthetic_data,
    tmp_path,
):
    _, _, query, mask = synthetic_data

    strategy.executable = (
        tmp_path / "nonexistent.exe"
    )

    with pytest.raises(FileNotFoundError):
        strategy.search_batch(
            queries=query[None, :],
            filter_masks=mask[None, :],
        )


# =====================================================
# Native result parsing tests
# =====================================================

@pytest.fixture
def valid_output():
    """Valid CSV output for one case with k=3."""

    return pd.DataFrame({
        "case_id": [0],
        "repetition": [0],
        "latency_ms": [0.1],
        "num_results": [3],
        "id_0": [1],
        "id_1": [3],
        "id_2": [5],
        "distance_0": [1.0],
        "distance_1": [9.0],
        "distance_2": [25.0],
    })


def parse_output(
    strategy,
    synthetic_data,
    tmp_path,
    frame,
):
    _, _, _, mask = synthetic_data

    path = tmp_path / "results.csv"

    frame.to_csv(path, index=False)

    return strategy._parse_results(
        output_path=path,
        filter_masks=mask[None, :],
        k=3,
        repetitions=1,
    )


def test_parse_valid_output(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
):
    results = parse_output(
        strategy,
        synthetic_data,
        tmp_path,
        valid_output,
    )

    assert len(results) == 1

    item = results[0]

    assert isinstance(item, TimedSearchResult)
    assert isinstance(item.result, SearchResult)

    assert item.case_id == 0
    assert item.repetition == 0
    assert item.latency_ms == pytest.approx(0.1)

    np.testing.assert_array_equal(
        item.result.ids,
        [1, 3, 5],
    )

    np.testing.assert_allclose(
        item.result.distances,
        [1.0, 9.0, 25.0],
    )


def test_parse_incomplete_results(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
):
    valid_output.loc[0, "num_results"] = 2
    valid_output.loc[0, "id_2"] = -1
    valid_output.loc[0, "distance_2"] = np.nan

    results = parse_output(
        strategy,
        synthetic_data,
        tmp_path,
        valid_output,
    )

    np.testing.assert_array_equal(
        results[0].result.ids,
        [1, 3],
    )

    np.testing.assert_allclose(
        results[0].result.distances,
        [1.0, 9.0],
    )


def test_parse_empty_results(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
):
    valid_output.loc[0, "num_results"] = 0

    for i in range(3):
        valid_output.loc[0, f"id_{i}"] = -1
        valid_output.loc[0, f"distance_{i}"] = np.nan

    results = parse_output(
        strategy,
        synthetic_data,
        tmp_path,
        valid_output,
    )

    assert len(results[0].result.ids) == 0
    assert len(results[0].result.distances) == 0


@pytest.mark.parametrize(
    "column,value",
    [
        ("case_id", 1),
        ("repetition", 1),
        ("latency_ms", -0.1),
        ("latency_ms", np.nan),
        ("latency_ms", np.inf),
        ("num_results", 2),
        ("id_0", -2),
        ("id_0", 100),
        ("id_0", 2),
        ("id_1", 1),
        ("distance_0", -1.0),
        ("distance_0", np.nan),
        ("distance_0", np.inf),
        ("distance_1", 0.5),
    ],
)
def test_reject_invalid_output(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
    column,
    value,
):
    valid_output.loc[0, column] = value

    with pytest.raises(RuntimeError):
        parse_output(
            strategy,
            synthetic_data,
            tmp_path,
            valid_output,
        )


def test_reject_missing_columns(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
):
    invalid = valid_output.drop(
        columns=["distance_2"]
    )

    with pytest.raises(RuntimeError):
        parse_output(
            strategy,
            synthetic_data,
            tmp_path,
            invalid,
        )


def test_reject_missing_records(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
):
    invalid = valid_output.iloc[:0]

    with pytest.raises(RuntimeError):
        parse_output(
            strategy,
            synthetic_data,
            tmp_path,
            invalid,
        )


def test_reject_duplicate_records(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
):
    invalid = pd.concat(
        [valid_output, valid_output],
        ignore_index=True,
    )

    with pytest.raises(RuntimeError):
        parse_output(
            strategy,
            synthetic_data,
            tmp_path,
            invalid,
        )


def test_reject_nontrailing_sentinel(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
):
    valid_output.loc[0, "num_results"] = 2
    valid_output.loc[0, "id_1"] = -1
    valid_output.loc[0, "distance_1"] = np.nan

    with pytest.raises(RuntimeError):
        parse_output(
            strategy,
            synthetic_data,
            tmp_path,
            valid_output,
        )


def test_reject_invalid_sentinel_distance(
    strategy,
    synthetic_data,
    tmp_path,
    valid_output,
):
    valid_output.loc[0, "num_results"] = 2
    valid_output.loc[0, "id_2"] = -1

    # Missing ID must have a NaN distance.
    valid_output.loc[0, "distance_2"] = 0.0

    with pytest.raises(RuntimeError):
        parse_output(
            strategy,
            synthetic_data,
            tmp_path,
            valid_output,
        )


# =====================================================
# Subprocess failure handling
# =====================================================

def test_subprocess_failure(
    strategy,
    synthetic_data,
    tmp_path,
    monkeypatch,
):
    _, _, query, mask = synthetic_data

    fake_executable = tmp_path / "fake.exe"
    fake_executable.touch()

    strategy.executable = fake_executable
    strategy.runtime_bin_dir = None

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=command,
            output="Native stdout",
            stderr="Native error",
        )

    monkeypatch.setattr(
        subprocess,
        "run",
        fake_run,
    )

    with pytest.raises(
        RuntimeError,
        match="ACORN executable failed",
    ):
        strategy.search_batch(
            queries=query[None, :],
            filter_masks=mask[None, :],
            k=5,
        )


def test_subprocess_timeout(
    strategy,
    synthetic_data,
    tmp_path,
    monkeypatch,
):
    _, _, query, mask = synthetic_data

    fake_executable = tmp_path / "fake.exe"
    fake_executable.touch()

    strategy.executable = fake_executable
    strategy.runtime_bin_dir = None

    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=command,
            timeout=1,
        )

    monkeypatch.setattr(
        subprocess,
        "run",
        fake_run,
    )

    with pytest.raises(
        RuntimeError,
        match="timed out",
    ):
        strategy.search_batch(
            queries=query[None, :],
            filter_masks=mask[None, :],
            k=5,
        )


def test_missing_output_file(
    strategy,
    synthetic_data,
    tmp_path,
    monkeypatch,
):
    _, _, query, mask = synthetic_data

    fake_executable = tmp_path / "fake.exe"
    fake_executable.touch()

    strategy.executable = fake_executable
    strategy.runtime_bin_dir = None

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        subprocess,
        "run",
        fake_run,
    )

    with pytest.raises(
        RuntimeError,
        match="did not produce an output CSV",
    ):
        strategy.search_batch(
            queries=query[None, :],
            filter_masks=mask[None, :],
            k=5,
        )


# =====================================================
# Native integration tests
# =====================================================

@pytest.mark.skipif(
    not EXE.is_file(),
    reason="Native ACORN executable not built",
)
def test_native_search_filter_cases(
    strategy,
    synthetic_data,
):
    vectors, _, query, mask = synthetic_data

    queries = np.repeat(
        query[None, :],
        repeats=4,
        axis=0,
    )

    masks = np.zeros(
        (4, len(vectors)),
        dtype=bool,
    )

    masks[0] = True
    masks[1] = mask
    masks[2] = False
    masks[3, [1, 3]] = True

    expected = {
        0: [0, 1, 2, 3, 4],
        1: [1, 3, 5, 7, 9],
        2: [],
        3: [1, 3],
    }

    results = strategy.search_batch(
        queries=queries,
        filter_masks=masks,
        k=5,
        warmup_queries=4,
        repetitions=2,
    )

    assert len(results) == 8

    for item in results:

        expected_ids = np.array(
            expected[item.case_id],
            dtype=np.int64,
        )

        np.testing.assert_array_equal(
            item.result.ids,
            expected_ids,
        )

        np.testing.assert_allclose(
            item.result.distances,
            expected_ids.astype(np.float64) ** 2,
        )

        assert np.isfinite(item.latency_ms)
        assert item.latency_ms >= 0


@pytest.mark.skipif(
    not EXE.is_file(),
    reason="Native ACORN executable not built",
)
def test_native_distinct_queries(
    strategy,
    synthetic_data,
):
    vectors, _, _, _ = synthetic_data

    queries = np.zeros(
        (3, 4),
        dtype=np.float32,
    )

    queries[:, 0] = [0.0, 50.25, 99.0]

    masks = np.ones(
        (3, len(vectors)),
        dtype=bool,
    )

    # Different predicates for each query.
    masks[1] = np.arange(len(vectors)) % 2 == 0
    masks[2] = np.arange(len(vectors)) % 2 == 1

    k = 5

    results = strategy.search_batch(
        queries=queries,
        filter_masks=masks,
        k=k,
        warmup_queries=3,
        repetitions=2,
    )

    assert len(results) == 6

    for item in results:

        case_id = item.case_id
        query = queries[case_id]
        mask = masks[case_id]

        eligible_ids = np.flatnonzero(mask)

        differences = (
            vectors[eligible_ids].astype(np.float64)
            - query.astype(np.float64)
        )

        exact_distances = np.sum(
            differences ** 2,
            axis=1,
        )

        order = np.argsort(
            exact_distances,
            kind="stable",
        )[:k]

        expected_ids = eligible_ids[order]
        expected_distances = exact_distances[order]

        np.testing.assert_array_equal(
            item.result.ids,
            expected_ids,
        )

        np.testing.assert_allclose(
            item.result.distances,
            expected_distances,
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.skipif(
    not EXE.is_file(),
    reason="Native ACORN executable not built",
)
def test_native_acorn_one(
    synthetic_data,
):
    vectors, metadata, query, mask = synthetic_data

    strategy = ACORNStrategy(
        metadata=metadata,
        M=16,
        gamma=1,
        M_beta=32,
        ef_search=100,
    )

    strategy.build(vectors)

    results = strategy.search_batch(
        queries=query[None, :],
        filter_masks=mask[None, :],
        k=5,
        warmup_queries=1,
        repetitions=2,
    )

    assert len(results) == 2

    for item in results:

        ids = item.result.ids
        distances = item.result.distances

        assert len(ids) <= 5
        assert np.all(ids >= 0)
        assert np.all(ids < len(vectors))
        assert np.all(mask[ids])
        assert len(np.unique(ids)) == len(ids)

        expected_distances = np.sum(
            (
                vectors[ids].astype(np.float64)
                - query.astype(np.float64)
            ) ** 2,
            axis=1,
        )

        np.testing.assert_allclose(
            distances,
            expected_distances,
            rtol=1e-5,
            atol=1e-5,
        )
