
from pathlib import Path
import argparse

import pandas as pd

from src.benchmark import (
    load_benchmark_data,
    resolve_parameters,
    make_parameter_id,
)

from src.metrics import (
    summarize_query_results,
    summarize_configuration_results,
)

from src.tuning import (
    attach_configuration_metadata,
    select_best_parameters,
)

from scripts.tuning.tune_parameters import (
    execute_tuning_plan,
    validate_tuning_results,
    print_tuning_plan,
)


ROOT = Path(__file__).resolve().parents[2]

KEY_COLUMNS = [
    "strategy",
    "filter_id",
    "parameter_id",
]


def build_refinement_plan(data) -> list[dict]:
    """Generate targeted Stage B tuning configurations."""

    config = data.config["refinement"]

    plan = []

    def add_candidates(
        strategy_name,
        filter_ids,
        candidates,
        refinement_group,
    ):

        for filter_id in filter_ids:

            if filter_id not in data.masks:
                raise ValueError(
                    f"Unknown filter: {filter_id}"
                )

            for overrides in candidates:

                parameters = resolve_parameters(
                    data,
                    strategy_name,
                    overrides,
                )

                if parameters["ef_search"] < data.k:
                    raise ValueError("ef_search below k")

                if strategy_name == "postfilter":

                    candidate_count = parameters[
                        "candidate_count"
                    ]

                    if not (
                        data.k
                        <= candidate_count
                        <= len(data.vectors)
                    ):
                        raise ValueError(
                            "Invalid candidate count"
                        )

                    if (
                        parameters["ef_search"]
                        < candidate_count
                    ):
                        raise ValueError(
                            "ef_search below candidate count"
                        )

                elif strategy_name == "acorn":

                    M = parameters["M"]
                    gamma = parameters["gamma"]
                    M_beta = parameters["M_beta"]

                    if M < 2 or gamma < 1:
                        raise ValueError(
                            "Invalid ACORN graph parameters"
                        )

                    if not 1 <= M_beta <= 2 * M * gamma:
                        raise ValueError(
                            "Invalid ACORN M_beta"
                        )

                parameter_id = make_parameter_id(
                    strategy_name,
                    parameters,
                )

                plan.append({
                    "strategy": strategy_name,
                    "filter_id": filter_id,
                    "parameter_id": parameter_id,
                    "overrides": dict(overrides),
                    "refinement_group": refinement_group,
                })

    # B1: Larger postfilter candidate pools.
    section = config["postfilter_expansion"]

    add_candidates(
        "postfilter",
        section["filters"],
        section["candidates"],
        "postfilter_expansion",
    )

    # B2: Alternative ACORN graph configurations.
    section = config["acorn_graph"]

    graph_candidates = [
        {
            **variant,
            "ef_search": ef_search,
        }
        for variant in section["variants"]
        for ef_search in section["ef_search_values"]
    ]

    add_candidates(
        "acorn",
        section["filters"],
        graph_candidates,
        "acorn_graph",
    )

    # B3: Lower ACORN search effort.
    section = config["acorn_lower_effort"]

    add_candidates(
        "acorn",
        section["filters"],
        [
            {"ef_search": value}
            for value in section["ef_search_values"]
        ],
        "acorn_lower_effort",
    )

    # B3: Lower postfilter search effort.
    section = config["postfilter_lower_effort"]

    add_candidates(
        "postfilter",
        section["filters"],
        section["candidates"],
        "postfilter_lower_effort",
    )

    keys = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
        )
        for item in plan
    }

    if not plan:
        raise ValueError("Empty refinement plan")

    if len(keys) != len(plan):
        raise ValueError(
            "Duplicate refinement configurations"
        )

    return plan


# =====================================================
# Stage A results and combined candidate summaries
# =====================================================

def validate_no_overlap(
    initial_summary: pd.DataFrame,
    plan: list[dict],
) -> None:
    """Reject configurations already evaluated in Stage A."""

    initial_keys = set(
        initial_summary[KEY_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    )

    refinement_keys = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
        )
        for item in plan
    }

    overlap = initial_keys & refinement_keys

    if overlap:
        raise ValueError(
            f"Refinement duplicates Stage A: "
            f"{sorted(overlap)}"
        )


def load_initial_summary(
    data,
    summary_dir: Path,
) -> pd.DataFrame:
    """Load and check the original tuning summary."""

    path = summary_dir / "parameter_tuning_summary.csv"

    summary = pd.read_csv(path)

    if summary.empty:
        raise ValueError("Empty initial tuning summary")

    if summary.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate initial configurations"
        )

    if set(summary["split"]) != {"tuning"}:
        raise ValueError("Invalid initial tuning split")

    if not (
        summary["num_queries"] == len(data.tuning_ids)
    ).all():
        raise ValueError(
            "Initial tuning query count mismatch"
        )

    expected_searches = (
        len(data.tuning_ids)
        * data.config["benchmark"]["repetitions"]
    )

    if not (
        summary["num_searches"] == expected_searches
    ).all():
        raise ValueError(
            "Initial repetition count mismatch"
        )

    expected_pairs = {
        (strategy, filter_id)
        for strategy in data.config["strategies"]
        for filter_id in data.masks
    }

    actual_pairs = set(
        summary[
            ["strategy", "filter_id"]
        ].itertuples(index=False, name=None)
    )

    if actual_pairs != expected_pairs:
        raise ValueError(
            "Incomplete initial workload coverage"
        )

    return summary


def combine_candidate_summaries(
    initial_summary: pd.DataFrame,
    refinement_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Combine Stage A and Stage B without losing provenance."""

    initial = initial_summary.copy()
    refinement = refinement_summary.copy()

    initial["tuning_stage"] = "A"
    initial["refinement_group"] = "initial_grid"

    refinement["tuning_stage"] = "B"

    combined = pd.concat(
        [initial, refinement],
        ignore_index=True,
    )

    if combined.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate combined configurations"
        )

    return combined


# =====================================================
# Aggregate refinement measurements
# =====================================================

def summarize_refinement(
    data,
    plan,
    results,
    runtime_summary,
):

    validate_tuning_results(
        data,
        plan,
        results,
    )

    target_recall = data.config["search"][
        "target_recall"
    ]

    query_summary = summarize_query_results(
        results
    )

    configuration_summary = (
        summarize_configuration_results(
            results,
            target_recall=target_recall,
        )
    )

    query_summary = attach_configuration_metadata(
        query_summary,
        results,
    )

    configuration_summary = (
        attach_configuration_metadata(
            configuration_summary,
            results,
        )
    )

    plan_metadata = pd.DataFrame([
        {
            "strategy": item["strategy"],
            "filter_id": item["filter_id"],
            "parameter_id": item["parameter_id"],
            "refinement_group": item[
                "refinement_group"
            ],
        }
        for item in plan
    ])

    configuration_summary = configuration_summary.merge(
        runtime_summary,
        on=KEY_COLUMNS,
        validate="one_to_one",
    )

    configuration_summary = configuration_summary.merge(
        plan_metadata,
        on=KEY_COLUMNS,
        validate="one_to_one",
    )

    query_summary = query_summary.merge(
        plan_metadata,
        on=KEY_COLUMNS,
        validate="many_to_one",
    )

    # Preserve exact local selectivity for later
    # query-level analysis.
    local_features = results[
        KEY_COLUMNS + [
            "query_id",
            "local_selectivity_exact",
        ]
    ].drop_duplicates()

    query_summary = query_summary.merge(
        local_features,
        on=KEY_COLUMNS + ["query_id"],
        validate="one_to_one",
    )

    if len(configuration_summary) != len(plan):
        raise RuntimeError(
            "Incorrect refinement summary size"
        )

    if len(query_summary) != (
        len(plan) * len(data.tuning_ids)
    ):
        raise RuntimeError(
            "Incorrect refinement query coverage"
        )

    if not (
        query_summary["num_repetitions"]
        == data.config["benchmark"]["repetitions"]
    ).all():
        raise RuntimeError(
            "Incomplete refinement repetitions"
        )

    query_summary["tuning_stage"] = "B"
    configuration_summary["tuning_stage"] = "B"

    return query_summary, configuration_summary


# =====================================================
# Main execution
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="Refine filtered ANN parameters"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Display refinement plan without searching",
    )

    args = parser.parse_args()

    data = load_benchmark_data()

    raw_dir = ROOT / data.config["output"]["raw_results"]

    summary_dir = (
        ROOT / data.config["output"]["summaries"] / "tuning"
    )

    initial_summary = load_initial_summary(
        data,
        summary_dir,
    )

    plan = build_refinement_plan(data)

    validate_no_overlap(
        initial_summary,
        plan,
    )

    print("Experimental artifacts loaded successfully.")
    print(f"Tuning queries: {len(data.tuning_ids)}")
    print(f"Held-out queries: {len(data.evaluation_ids)}")
    print(
        f"Initial configurations: {len(initial_summary)}"
    )

    print_tuning_plan(data, plan)

    print("\nRefinement groups:")

    group_counts = pd.Series([
        item["refinement_group"]
        for item in plan
    ]).value_counts()

    print(group_counts.to_string())

    if args.dry_run:

        print(
            "\nDry run complete. No searches executed."
        )

        return

    results, runtime_summary = execute_tuning_plan(
        data,
        plan,
    )

    query_summary, refinement_summary = (
        summarize_refinement(
            data,
            plan,
            results,
            runtime_summary,
        )
    )

    combined_summary = combine_candidate_summaries(
        initial_summary,
        refinement_summary,
    )

    target_recall = data.config["search"][
        "target_recall"
    ]

    # Exploratory selection across both stages.
    # These are not yet the final frozen settings.
    selected = select_best_parameters(
        combined_summary,
        target_recall=target_recall,
    )

    expected_selected = (
        len(data.config["strategies"])
        * len(data.masks)
    )

    if len(selected) != expected_selected:
        raise RuntimeError(
            "Unexpected selected configuration count"
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        raw_dir / "parameter_refinement.csv",
        index=False,
    )

    query_summary.to_csv(
        summary_dir / "parameter_refinement_queries.csv",
        index=False,
    )

    refinement_summary.to_csv(
        summary_dir / "parameter_refinement_summary.csv",
        index=False,
    )

    combined_summary.to_csv(
        summary_dir / "combined_parameter_tuning_summary.csv",
        index=False,
    )

    selected.to_csv(
        summary_dir / "refinement_selected_parameters.csv",
        index=False,
    )

    display_columns = [
        "strategy",
        "filter_id",
        "parameter_id",
        "mean_recall",
        "mean_latency_ms",
        "failure_rate",
        "meets_target_recall",
        "tuning_stage",
    ]

    print("\nStage B refinement results:")

    print(
        refinement_summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nExploratory selected parameter settings:")

    print(
        selected[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nRefinement validation checks:")

    print(f"Measured searches: {len(results)}")
    print(f"Query-level records: {len(query_summary)}")
    print(f"New configurations: {len(refinement_summary)}")
    print(f"Combined configurations: {len(combined_summary)}")
    print(f"Configurations selected: {len(selected)}")

    print("Held-out queries searched: 0")
    print("Complete measurement coverage: True")

    num_meeting_target = int(
        selected["meets_target_recall"].sum()
    )

    print(
        f"Selected configurations meeting recall target: "
        f"{num_meeting_target}/{len(selected)}"
    )

    print("\nConfiguration runtime by strategy (seconds):")

    print(
        runtime_summary.groupby("strategy")[
            "configuration_runtime_seconds"
        ].agg(["count", "mean", "sum"])
        .round(2)
        .to_string()
    )

    print("\nParameter refinement complete.")
    print("Stage A results preserved.")
    print("Final parameters have not been frozen.")


if __name__ == "__main__":
    main()
