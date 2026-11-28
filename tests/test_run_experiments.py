
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scripts.run_experiments import (
    file_sha256,
    load_frozen_parameters,
    verify_provenance,
    validate_frozen_parameters,
    build_evaluation_plan,
    validate_evaluation_results,
    build_workload_reference,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def frozen():

    path = ROOT / "configs" / "tuned_parameters.yaml"

    return load_frozen_parameters(path)


@pytest.fixture
def evaluation_data(frozen):

    with (
        ROOT / "configs" / "experiment.yaml"
    ).open("r", encoding="utf-8") as file:

        config = yaml.safe_load(file)

    tuning_ids = frozen["tuning_query_ids"]

    evaluation_ids = sorted(
        set(range(config["dataset"]["num_queries"]))
        - set(tuning_ids)
    )

    filter_ids = list(
        frozen["configurations"]["prefilter"]
    )

    return SimpleNamespace(
        config=config,
        k=config["search"]["k"],
        vectors=range(config["dataset"]["num_vectors"]),
        tuning_ids=tuning_ids,
        evaluation_ids=evaluation_ids,
        masks=dict.fromkeys(filter_ids),
    )


def test_load_frozen_parameters(frozen):

    assert frozen["status"] == "frozen"


def test_reject_provisional_parameters(tmp_path):

    path = tmp_path / "parameters.yaml"

    path.write_text(
        "status: provisional\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_frozen_parameters(path)


def test_frozen_parameters_valid(
    evaluation_data,
    frozen,
):

    validate_frozen_parameters(
        evaluation_data,
        frozen,
    )


def test_evaluation_plan_size(
    evaluation_data,
    frozen,
):

    plan = build_evaluation_plan(
        evaluation_data,
        frozen,
    )

    assert len(plan) == 18

    for strategy in [
        "prefilter",
        "postfilter",
        "acorn",
    ]:

        assert sum(
            item["strategy"] == strategy
            for item in plan
        ) == 6


def test_evaluation_plan_unique(
    evaluation_data,
    frozen,
):

    plan = build_evaluation_plan(
        evaluation_data,
        frozen,
    )

    keys = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
        )
        for item in plan
    }

    assert len(keys) == len(plan)


def test_reject_changed_recall_target(
    evaluation_data,
    frozen,
):

    modified = deepcopy(frozen)
    modified["target_recall"] = 0.98

    with pytest.raises(ValueError):

        build_evaluation_plan(
            evaluation_data,
            modified,
        )


def test_reject_changed_query_ids(
    evaluation_data,
    frozen,
):

    modified = deepcopy(frozen)

    modified["tuning_query_ids"][0] = (
        evaluation_data.evaluation_ids[0]
    )

    with pytest.raises(ValueError):

        build_evaluation_plan(
            evaluation_data,
            modified,
        )


def test_reject_missing_configuration(
    evaluation_data,
    frozen,
):

    modified = deepcopy(frozen)

    del modified["configurations"][
        "acorn"
    ]["corr_005"]

    with pytest.raises(ValueError):

        build_evaluation_plan(
            evaluation_data,
            modified,
        )


def test_reject_changed_graph(
    evaluation_data,
    frozen,
):

    modified = deepcopy(frozen)

    modified["configurations"]["acorn"][
        "corr_005"
    ]["parameters"]["M_beta"] = 16

    with pytest.raises(ValueError):

        build_evaluation_plan(
            evaluation_data,
            modified,
        )


def test_reject_invalid_parameter_id(
    evaluation_data,
    frozen,
):

    modified = deepcopy(frozen)

    modified["configurations"]["acorn"][
        "corr_005"
    ]["parameter_id"] = "incorrect"

    with pytest.raises(ValueError):

        build_evaluation_plan(
            evaluation_data,
            modified,
        )


def test_provenance_verification(tmp_path):

    config_path = tmp_path / "experiment.yaml"

    raw_dir = tmp_path / "raw"
    summary_dir = tmp_path / "summaries"

    raw_dir.mkdir()
    summary_dir.mkdir()

    paths = {
        "experiment_config_sha256": config_path,

        "selection_sha256": (
            summary_dir
            / "consistent_selected_parameters.csv"
        ),

        "confirmation_raw_sha256": (
            raw_dir
            / "final_parameter_validation.csv"
        ),

        "confirmation_summary_sha256": (
            summary_dir
            / "final_parameter_validation_summary.csv"
        ),
    }

    for path in paths.values():

        path.write_text(
            "original content",
            encoding="utf-8",
        )

    frozen = {
        "provenance": {
            key: file_sha256(path)
            for key, path in paths.items()
        }
    }

    verify_provenance(
        frozen,
        config_path,
        raw_dir,
        summary_dir,
    )

    config_path.write_text(
        "modified content",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError):

        verify_provenance(
            frozen,
            config_path,
            raw_dir,
            summary_dir,
        )


@pytest.fixture
def measurement_fixture():

    data = SimpleNamespace(
        config={
            "benchmark": {
                "repetitions": 2,
            },
        },
        k=10,
        tuning_ids=[0, 1],
        evaluation_ids=[2, 3],
    )

    plan = [
        {
            "strategy": "prefilter",
            "filter_id": "corr_005",
            "parameter_id": "prefilter_exact",
        },
        {
            "strategy": "acorn",
            "filter_id": "corr_005",
            "parameter_id": "acorn_test",
        },
    ]

    rows = []

    for item in plan:

        for query_id in data.evaluation_ids:

            for repetition in range(2):

                rows.append({
                    **item,
                    "query_id": query_id,
                    "repetition": repetition,
                    "split": "evaluation",
                    "recall_at_k": (
                        1.0
                        if item["strategy"] == "prefilter"
                        else 0.5
                    ),
                    "latency_ms": 0.1,
                    "num_results": 10,
                    "failure": False,
                })

    return data, plan, pd.DataFrame(rows)


def test_valid_evaluation_results(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    validate_evaluation_results(
        data,
        plan,
        results,
    )


def test_reject_missing_measurement(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    with pytest.raises(RuntimeError):

        validate_evaluation_results(
            data,
            plan,
            results.iloc[:-1],
        )


def test_reject_duplicate_measurement(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    results.iloc[-1] = results.iloc[0]

    with pytest.raises(RuntimeError):

        validate_evaluation_results(
            data,
            plan,
            results,
        )


def test_reject_tuning_query(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    results.loc[0, "query_id"] = 0

    with pytest.raises(RuntimeError):

        validate_evaluation_results(
            data,
            plan,
            results,
        )


def test_reject_wrong_split(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    results.loc[0, "split"] = "tuning"

    with pytest.raises(RuntimeError):

        validate_evaluation_results(
            data,
            plan,
            results,
        )


def test_reject_invalid_latency(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    results.loc[0, "latency_ms"] = -1.0

    with pytest.raises(RuntimeError):

        validate_evaluation_results(
            data,
            plan,
            results,
        )


def test_reject_incorrect_prefilter_recall(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    results.loc[0, "recall_at_k"] = 0.9

    with pytest.raises(RuntimeError):

        validate_evaluation_results(
            data,
            plan,
            results,
        )


def test_reject_inconsistent_failure_flag(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    results.loc[0, "num_results"] = 8

    with pytest.raises(RuntimeError):

        validate_evaluation_results(
            data,
            plan,
            results,
        )


def test_accept_low_approximate_recall(
    measurement_fixture,
):

    data, plan, results = measurement_fixture

    results.loc[
        results["strategy"] == "acorn",
        "recall_at_k",
    ] = 0.0

    validate_evaluation_results(
        data,
        plan,
        results,
    )


@pytest.fixture
def workload_candidates():

    return pd.DataFrame([
        {
            "strategy": "prefilter",
            "filter_id": "corr_005",
            "mean_recall": 1.0,
            "mean_latency_ms": 0.1,
        },
        {
            "strategy": "postfilter",
            "filter_id": "corr_005",
            "mean_recall": 0.98,
            "mean_latency_ms": 1.0,
        },
        {
            "strategy": "acorn",
            "filter_id": "corr_005",
            "mean_recall": 0.52,
            "mean_latency_ms": 0.08,
        },
    ])


def test_reference_rejects_low_recall(
    workload_candidates,
):

    reference = build_workload_reference(
        workload_candidates,
        target_recall=0.95,
    )

    assert len(reference) == 1

    assert (
        reference.iloc[0]["strategy"]
        == "prefilter"
    )


def test_reference_selects_fastest_qualifying(
    workload_candidates,
):

    workload_candidates.loc[
        workload_candidates["strategy"] == "acorn",
        "mean_recall",
    ] = 0.96

    reference = build_workload_reference(
        workload_candidates,
        target_recall=0.95,
    )

    assert (
        reference.iloc[0]["strategy"]
        == "acorn"
    )


def test_reference_recall_tie_break(
    workload_candidates,
):

    workload_candidates.loc[
        workload_candidates["strategy"] == "acorn",
        "mean_recall",
    ] = 0.96

    workload_candidates.loc[
        workload_candidates["strategy"] == "acorn",
        "mean_latency_ms",
    ] = 0.1

    reference = build_workload_reference(
        workload_candidates,
        target_recall=0.95,
    )

    assert (
        reference.iloc[0]["strategy"]
        == "prefilter"
    )


def test_reference_rejects_no_qualifying_strategy(
    workload_candidates,
):

    workload_candidates["mean_recall"] = 0.5

    with pytest.raises(RuntimeError):

        build_workload_reference(
            workload_candidates,
            target_recall=0.95,
        )
