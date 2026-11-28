
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.tuning.refine_parameters import (
    build_refinement_plan,
    validate_no_overlap,
    combine_candidate_summaries,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def refinement_data():

    with (
        ROOT / "configs" / "experiment.yaml"
    ).open("r", encoding="utf-8") as file:

        config = yaml.safe_load(file)

    return SimpleNamespace(
        config=config,
        k=config["search"]["k"],
        vectors=np.zeros((10000, 1)),
        masks={
            "uncorr_005": None,
            "uncorr_025": None,
            "uncorr_075": None,
            "corr_005": None,
            "corr_025": None,
            "corr_075": None,
        },
    )


def test_refinement_plan_size(refinement_data):

    plan = build_refinement_plan(refinement_data)

    assert len(plan) == 34


@pytest.mark.parametrize(
    "group, expected_count",
    [
        ("postfilter_expansion", 8),
        ("acorn_graph", 12),
        ("acorn_lower_effort", 10),
        ("postfilter_lower_effort", 4),
    ],
)
def test_refinement_group_sizes(
    refinement_data,
    group,
    expected_count,
):

    plan = build_refinement_plan(refinement_data)

    assert sum(
        item["refinement_group"] == group
        for item in plan
    ) == expected_count


def test_refinement_unique_configurations(
    refinement_data,
):

    plan = build_refinement_plan(refinement_data)

    keys = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
        )
        for item in plan
    }

    assert len(keys) == len(plan)


def test_postfilter_expansion_filters(
    refinement_data,
):

    plan = build_refinement_plan(refinement_data)

    filters = {
        item["filter_id"]
        for item in plan
        if item["refinement_group"]
        == "postfilter_expansion"
    }

    assert filters == {"corr_005", "corr_025"}


def test_acorn_graph_filters(refinement_data):

    plan = build_refinement_plan(refinement_data)

    filters = {
        item["filter_id"]
        for item in plan
        if item["refinement_group"] == "acorn_graph"
    }

    assert filters == {"corr_005"}


def test_acorn_lower_effort_filters(
    refinement_data,
):

    plan = build_refinement_plan(refinement_data)

    filters = {
        item["filter_id"]
        for item in plan
        if item["refinement_group"]
        == "acorn_lower_effort"
    }

    assert filters == {
        "corr_025",
        "corr_075",
        "uncorr_005",
        "uncorr_025",
        "uncorr_075",
    }


def test_invalid_filter(refinement_data):

    refinement_data.config["refinement"][
        "acorn_graph"
    ]["filters"] = ["unknown"]

    with pytest.raises(ValueError):

        build_refinement_plan(refinement_data)


def test_invalid_acorn_graph(refinement_data):

    refinement_data.config["refinement"][
        "acorn_graph"
    ]["variants"] = [
        {"M": 32, "gamma": 1, "M_beta": 1000}
    ]

    with pytest.raises(ValueError):

        build_refinement_plan(refinement_data)


def test_invalid_candidate_count(refinement_data):

    refinement_data.config["refinement"][
        "postfilter_expansion"
    ]["candidates"] = [
        {
            "ef_search": 20000,
            "candidate_count": 20000,
        }
    ]

    with pytest.raises(ValueError):

        build_refinement_plan(refinement_data)


def test_invalid_postfilter_ef(refinement_data):

    refinement_data.config["refinement"][
        "postfilter_expansion"
    ]["candidates"] = [
        {
            "ef_search": 100,
            "candidate_count": 2000,
        }
    ]

    with pytest.raises(ValueError):

        build_refinement_plan(refinement_data)


def test_duplicate_refinement_candidate(
    refinement_data,
):

    candidates = refinement_data.config[
        "refinement"
    ]["postfilter_expansion"]["candidates"]

    candidates.append(candidates[0].copy())

    with pytest.raises(ValueError):

        build_refinement_plan(refinement_data)


@pytest.fixture
def initial_summary():

    return pd.DataFrame({
        "strategy": ["acorn"],
        "filter_id": ["corr_005"],
        "parameter_id": ["acorn_m32_g12_b32_ef64"],
        "mean_recall": [0.52],
        "mean_latency_ms": [0.0865],
    })


def test_no_initial_overlap(
    refinement_data,
    initial_summary,
):

    plan = build_refinement_plan(refinement_data)

    validate_no_overlap(initial_summary, plan)


def test_initial_overlap_rejected(initial_summary):

    plan = [{
        "strategy": "acorn",
        "filter_id": "corr_005",
        "parameter_id": "acorn_m32_g12_b32_ef64",
    }]

    with pytest.raises(ValueError):

        validate_no_overlap(initial_summary, plan)


def test_combine_summaries(initial_summary):

    refinement = pd.DataFrame({
        "strategy": ["acorn"],
        "filter_id": ["corr_005"],
        "parameter_id": ["acorn_m32_g4_b32_ef64"],
        "mean_recall": [0.96],
        "mean_latency_ms": [0.1],
        "refinement_group": ["acorn_graph"],
    })

    combined = combine_candidate_summaries(
        initial_summary,
        refinement,
    )

    assert len(combined) == 2

    assert set(combined["tuning_stage"]) == {
        "A", "B"
    }

    # Original summary remains unchanged.
    assert "tuning_stage" not in initial_summary


def test_duplicate_combined_summary(initial_summary):

    with pytest.raises(ValueError):

        combine_candidate_summaries(
            initial_summary,
            initial_summary.copy(),
        )
