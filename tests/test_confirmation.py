
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scripts.tuning.confirm_parameters import (
    build_confirmation_plan,
    combine_confirmation_summaries,
    evaluate_acorn_graphs,
    select_consistent_parameters,
)


ROOT = Path(__file__).resolve().parents[1]

FILTER_IDS = [
    "corr_005",
    "corr_025",
    "corr_075",
    "uncorr_005",
    "uncorr_025",
    "uncorr_075",
]


@pytest.fixture
def confirmation_data():

    with (
        ROOT / "configs" / "experiment.yaml"
    ).open("r", encoding="utf-8") as file:

        config = yaml.safe_load(file)

    return SimpleNamespace(
        config=config,
        k=config["search"]["k"],
        masks=dict.fromkeys(FILTER_IDS),
    )


@pytest.fixture
def previous_summary():

    return pd.DataFrame({
        "strategy": ["acorn", "acorn"],
        "filter_id": ["corr_005", "corr_005"],
        "parameter_id": [
            "acorn_m32_g12_b16_ef64",
            "acorn_m32_g12_b16_ef256",
        ],
        "tuning_stage": ["B", "B"],
    })


def test_confirmation_plan_size(
    confirmation_data,
    previous_summary,
):

    plan = build_confirmation_plan(
        confirmation_data,
        previous_summary,
    )

    assert len(plan) == 34


def test_confirmation_without_previous_candidates(
    confirmation_data,
    previous_summary,
):

    plan = build_confirmation_plan(
        confirmation_data,
        previous_summary.iloc[0:0],
    )

    assert len(plan) == 36


def test_previous_candidates_excluded(
    confirmation_data,
    previous_summary,
):

    plan = build_confirmation_plan(
        confirmation_data,
        previous_summary,
    )

    corr_005 = [
        item for item in plan
        if item["filter_id"] == "corr_005"
    ]

    assert len(corr_005) == 4

    assert {
        item["overrides"]["ef_search"]
        for item in corr_005
    } == {16, 24, 32, 128}


def test_consistent_graph_parameters(
    confirmation_data,
    previous_summary,
):

    plan = build_confirmation_plan(
        confirmation_data,
        previous_summary,
    )

    for item in plan:

        assert item["strategy"] == "acorn"

        parameters = item["overrides"]

        assert parameters["M"] == 32
        assert parameters["gamma"] == 12
        assert parameters["M_beta"] == 16


def test_invalid_confirmation_filter(
    confirmation_data,
    previous_summary,
):

    confirmation_data.config["confirmation"][
        "acorn_graph"
    ]["filters"] = ["unknown"]

    with pytest.raises(ValueError):

        build_confirmation_plan(
            confirmation_data,
            previous_summary,
        )


def test_invalid_confirmation_ef(
    confirmation_data,
    previous_summary,
):

    confirmation_data.config["confirmation"][
        "acorn_graph"
    ]["ef_search_values"] = [1]

    with pytest.raises(ValueError):

        build_confirmation_plan(
            confirmation_data,
            previous_summary,
        )


def test_duplicate_confirmation_candidate(
    confirmation_data,
    previous_summary,
):

    confirmation_data.config["confirmation"][
        "acorn_graph"
    ]["ef_search_values"] = [16, 16]

    with pytest.raises(ValueError):

        build_confirmation_plan(
            confirmation_data,
            previous_summary,
        )


def test_invalid_confirmation_graph(
    confirmation_data,
    previous_summary,
):

    confirmation_data.config["confirmation"][
        "acorn_graph"
    ]["M_beta"] = 1000

    with pytest.raises(ValueError):

        build_confirmation_plan(
            confirmation_data,
            previous_summary,
        )


def test_combined_stage_labels(previous_summary):

    confirmation = pd.DataFrame({
        "strategy": ["acorn"],
        "filter_id": ["corr_025"],
        "parameter_id": [
            "acorn_m32_g12_b16_ef16"
        ],
        "tuning_stage": ["B"],
    })

    combined = combine_confirmation_summaries(
        previous_summary,
        confirmation,
    )

    assert len(combined) == 3

    assert set(combined["tuning_stage"]) == {
        "B", "C"
    }

    assert confirmation.iloc[0]["tuning_stage"] == "B"


def test_duplicate_combined_candidates(previous_summary):

    with pytest.raises(ValueError):

        combine_confirmation_summaries(
            previous_summary,
            previous_summary.copy(),
        )


@pytest.fixture
def graph_candidates():

    rows = []

    for M_beta in [16, 32]:

        for filter_id in FILTER_IDS:

            recall = 0.98

            if M_beta == 32 and filter_id == "corr_005":
                recall = 0.52

            rows.append({
                "strategy": "acorn",
                "filter_id": filter_id,
                "parameter_id": (
                    f"acorn_m32_g12_b{M_beta}_ef64"
                ),
                "M": 32,
                "gamma": 12,
                "M_beta": M_beta,
                "ef_search": 64,
                "mean_recall": recall,
                "mean_latency_ms": (
                    0.2 if M_beta == 16 else 0.05
                ),
                "failure_rate": 0.0,
                "meets_target_recall": recall >= 0.95,
            })

    return pd.DataFrame(rows)


def test_graph_selection_prioritizes_recall(
    graph_candidates,
):

    summary, selections = evaluate_acorn_graphs(
        graph_candidates,
        FILTER_IDS,
        target_recall=0.95,
    )

    assert len(summary) == 2
    assert len(selections) == 12

    best = summary.iloc[0]

    assert best["M_beta"] == 16
    assert best["num_meeting_target"] == 6
    assert bool(best["all_meet_target"])


def test_graph_selection_prefers_lower_latency(
    graph_candidates,
):

    graph_candidates["mean_recall"] = 1.0
    graph_candidates["meets_target_recall"] = True

    summary, _ = evaluate_acorn_graphs(
        graph_candidates,
        FILTER_IDS,
        target_recall=0.95,
    )

    assert summary.iloc[0]["M_beta"] == 32


def test_incomplete_graph_excluded(
    graph_candidates,
):

    incomplete = graph_candidates[
        ~(
            (graph_candidates["M_beta"] == 16)
            & (
                graph_candidates["filter_id"]
                == "corr_005"
            )
        )
    ]

    summary, selections = evaluate_acorn_graphs(
        incomplete,
        FILTER_IDS,
        target_recall=0.95,
    )

    assert len(summary) == 1
    assert summary.iloc[0]["M_beta"] == 32
    assert len(selections) == 6


def test_no_complete_graph_rejected(
    graph_candidates,
):

    incomplete = graph_candidates[
        graph_candidates["filter_id"] != "corr_005"
    ]

    with pytest.raises(RuntimeError):

        evaluate_acorn_graphs(
            incomplete,
            FILTER_IDS,
            target_recall=0.95,
        )


def test_consistent_parameter_selection(
    graph_candidates,
):

    baseline_rows = []

    for strategy in ["prefilter", "postfilter"]:

        for filter_id in FILTER_IDS:

            baseline_rows.append({
                "strategy": strategy,
                "filter_id": filter_id,
                "parameter_id": f"{strategy}_test",
                "mean_recall": 1.0,
                "mean_latency_ms": 1.0,
                "failure_rate": 0.0,
                "meets_target_recall": True,
            })

    combined = pd.concat(
        [
            graph_candidates,
            pd.DataFrame(baseline_rows),
        ],
        ignore_index=True,
    )

    _, graph_selections = evaluate_acorn_graphs(
        combined,
        FILTER_IDS,
        target_recall=0.95,
    )

    selected = select_consistent_parameters(
        combined,
        graph_selections,
        graph_id="acorn_m32_g12_b16",
        target_recall=0.95,
    )

    assert len(selected) == 18

    acorn = selected[
        selected["strategy"] == "acorn"
    ]

    assert len(acorn) == 6
    assert set(acorn["M_beta"]) == {16}


def test_unknown_graph_rejected(
    graph_candidates,
):

    _, selections = evaluate_acorn_graphs(
        graph_candidates,
        FILTER_IDS,
        target_recall=0.95,
    )

    with pytest.raises(ValueError):

        select_consistent_parameters(
            graph_candidates,
            selections,
            graph_id="unknown",
            target_recall=0.95,
        )
