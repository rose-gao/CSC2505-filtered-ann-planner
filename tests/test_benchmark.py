
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.benchmark import (
    BenchmarkData,
    SearchMeasurement,
    get_correlation_type,
    resolve_parameters,
    make_parameter_id,
    execute_searches,
    validate_measurement_coverage,
    run_configuration,
)

from src.strategies.base import SearchResult


@pytest.fixture
def benchmark_data():

    return BenchmarkData(
        config={
            "search": {"k": 2},
            "benchmark": {
                "num_threads": 1,
                "warmup_queries": 1,
                "repetitions": 2,
            },
            "strategies": [
                "prefilter",
                "postfilter",
                "acorn",
            ],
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
        },
        vectors=np.array(
            [[0], [1], [2], [3]],
            dtype=np.float32,
        ),
        queries=np.array(
            [[0], [1], [2]],
            dtype=np.float32,
        ),
        metadata={
            "uncorrelated": np.arange(4),
        },
        masks={
            "uncorr_050": np.array(
                [True, True, False, False]
            ),
        },
        ground_truth_ids={
            "uncorr_050": np.array([
                [0, 1],
                [1, 0],
                [1, 0],
            ]),
        },
        query_features=pd.DataFrame({
            "query_id": [0, 1, 2],
            "filter_id": ["uncorr_050"] * 3,
            "correlation_type": ["uncorrelated"] * 3,
            "global_selectivity": [0.5] * 3,
            "local_selectivity_exact": [0.5] * 3,
        }).set_index(["query_id", "filter_id"]),
        tuning_ids=np.array([0, 1]),
        evaluation_ids=np.array([2]),
    )


def test_query_splits(benchmark_data):

    np.testing.assert_array_equal(
        benchmark_data.get_query_ids("tuning"),
        [0, 1],
    )

    np.testing.assert_array_equal(
        benchmark_data.get_query_ids("evaluation"),
        [2],
    )


def test_invalid_split(benchmark_data):

    with pytest.raises(ValueError):
        benchmark_data.get_query_ids("all")


def test_query_split_copy(benchmark_data):

    ids = benchmark_data.get_query_ids("tuning")
    ids[0] = 99

    assert benchmark_data.tuning_ids[0] == 0


@pytest.mark.parametrize(
    "filter_id, expected",
    [
        ("uncorr_005", "uncorrelated"),
        ("corr_025", "correlated"),
    ],
)
def test_correlation_type(filter_id, expected):

    assert get_correlation_type(filter_id) == expected


def test_unknown_correlation_type():

    with pytest.raises(ValueError):
        get_correlation_type("unknown_005")


def test_default_parameters(benchmark_data):

    parameters = resolve_parameters(
        benchmark_data,
        "postfilter",
    )

    assert parameters["ef_search"] == 256
    assert parameters["candidate_count"] == 200


def test_parameter_overrides(benchmark_data):

    parameters = resolve_parameters(
        benchmark_data,
        "postfilter",
        {"ef_search": 512},
    )

    assert parameters["ef_search"] == 512
    assert parameters["candidate_count"] == 200

    # Original configuration remains unchanged.
    assert (
        benchmark_data.config["strategy_parameters"]
        ["postfilter"]["ef_search"]
        == 256
    )


def test_unknown_parameter(benchmark_data):

    with pytest.raises(ValueError):
        resolve_parameters(
            benchmark_data,
            "postfilter",
            {"unknown": 100},
        )


def test_unknown_strategy(benchmark_data):

    with pytest.raises(ValueError):
        resolve_parameters(
            benchmark_data,
            "unknown",
        )


@pytest.mark.parametrize(
    "strategy_name, expected",
    [
        ("prefilter", "prefilter_exact"),
        ("postfilter", "post_m32_efc200_ef256_c200"),
        ("acorn", "acorn_m32_g12_b32_ef256"),
    ],
)
def test_parameter_id(
    benchmark_data,
    strategy_name,
    expected,
):

    parameters = resolve_parameters(
        benchmark_data,
        strategy_name,
    )

    assert make_parameter_id(
        strategy_name,
        parameters,
    ) == expected


def test_distinct_parameter_ids(benchmark_data):

    first = resolve_parameters(
        benchmark_data,
        "acorn",
    )

    second = resolve_parameters(
        benchmark_data,
        "acorn",
        {"ef_search": 512},
    )

    assert (
        make_parameter_id("acorn", first)
        != make_parameter_id("acorn", second)
    )


def test_complete_measurement_coverage():

    results = pd.DataFrame({
        "query_id": [0, 1, 0, 1],
        "repetition": [0, 0, 1, 1],
    })

    validate_measurement_coverage(
        results,
        np.array([0, 1]),
        repetitions=2,
    )


@pytest.mark.parametrize(
    "query_ids, repetitions",
    [
        ([0, 1, 0], [0, 0, 1]),
        ([0, 1, 0, 0], [0, 0, 1, 1]),
        ([0, 1, 0, 2], [0, 0, 1, 1]),
        ([0, 1, 0, 1], [0, 0, 1, 2]),
    ],
)
def test_invalid_measurement_coverage(
    query_ids,
    repetitions,
):

    results = pd.DataFrame({
        "query_id": query_ids,
        "repetition": repetitions,
    })

    with pytest.raises(RuntimeError):
        validate_measurement_coverage(
            results,
            np.array([0, 1]),
            repetitions=2,
        )


def test_python_search_execution(benchmark_data):

    strategy = Mock()

    strategy.search.return_value = SearchResult(
        ids=np.array([0, 1]),
        distances=np.array([0, 1], dtype=np.float32),
    )

    measurements = list(execute_searches(
        strategy=strategy,
        strategy_name="prefilter",
        queries=benchmark_data.queries,
        query_ids=np.array([0, 1]),
        filter_mask=benchmark_data.masks["uncorr_050"],
        k=2,
        warmup_queries=1,
        repetitions=2,
    ))

    assert len(measurements) == 4

    # One warmup and four measured searches.
    assert strategy.search.call_count == 5

    assert [
        (item.query_id, item.repetition)
        for item in measurements
    ] == [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
    ]


def test_acorn_search_execution(benchmark_data):

    strategy = Mock()

    native_result = Mock(
        case_id=0,
        repetition=0,
        latency_ms=0.25,
        result=SearchResult(
            ids=np.array([1, 0]),
            distances=np.array(
                [1, 4],
                dtype=np.float32,
            ),
        ),
    )

    strategy.search_batch.return_value = [
        native_result
    ]

    measurements = list(execute_searches(
        strategy=strategy,
        strategy_name="acorn",
        queries=benchmark_data.queries,
        query_ids=np.array([2]),
        filter_mask=benchmark_data.masks["uncorr_050"],
        k=2,
        warmup_queries=1,
        repetitions=1,
    ))

    assert len(measurements) == 1

    measurement = measurements[0]

    # Native case 0 maps to original query ID 2.
    assert measurement.query_id == 2
    assert measurement.repetition == 0

    # Native latency is preserved exactly.
    assert measurement.latency_ms == 0.25
    assert measurement.result is native_result.result

    strategy.search_batch.assert_called_once()


@pytest.mark.parametrize(
    "split, expected_ids, expected_rows",
    [
        ("tuning", {0, 1}, 4),
        ("evaluation", {2}, 2),
    ],
)
def test_prefilter_configuration(
    benchmark_data,
    split,
    expected_ids,
    expected_rows,
):

    results = run_configuration(
        data=benchmark_data,
        strategy_name="prefilter",
        filter_id="uncorr_050",
        split=split,
    )

    assert len(results) == expected_rows
    assert set(results["query_id"]) == expected_ids

    assert (results["recall_at_k"] == 1.0).all()
    assert not results["failure"].any()
    assert (results["num_results"] == 2).all()
    assert (results["latency_ms"] > 0).all()

    assert set(results["repetition"]) == {0, 1}
    assert set(results["split"]) == {split}

    assert set(results["parameter_id"]) == {
        "prefilter_exact"
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"repetitions": 0},
        {"repetitions": -1},
        {"repetitions": True},
        {"warmup_queries": -1},
        {"warmup_queries": 3},
    ],
)
def test_invalid_benchmark_settings(
    benchmark_data,
    overrides,
):

    with pytest.raises(ValueError):

        run_configuration(
            data=benchmark_data,
            strategy_name="prefilter",
            filter_id="uncorr_050",
            split="tuning",
            **overrides,
        )


def test_unknown_filter(benchmark_data):

    with pytest.raises(ValueError):

        run_configuration(
            data=benchmark_data,
            strategy_name="prefilter",
            filter_id="unknown",
            split="tuning",
        )
