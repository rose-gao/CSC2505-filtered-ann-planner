
from pathlib import Path
import argparse

import pandas as pd

from src.benchmark import (
    load_benchmark_data,
    resolve_parameters,
    make_parameter_id,
)

from src.tuning import select_best_parameters

from scripts.tuning.tune_parameters import (
    execute_tuning_plan,
    print_tuning_plan,
)

from scripts.tuning.refine_parameters import (
    summarize_refinement,
    validate_no_overlap,
)


ROOT = Path(__file__).resolve().parents[2]

KEY_COLUMNS = [
    "strategy",
    "filter_id",
    "parameter_id",
]


def build_confirmation_plan(
    data,
    previous_summary: pd.DataFrame,
) -> list[dict]:
    """Generate previously untested ACORN configurations."""

    section = data.config["confirmation"]["acorn_graph"]

    existing_keys = set(
        previous_summary[KEY_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    )

    graph_parameters = {
        "M": section["M"],
        "gamma": section["gamma"],
        "M_beta": section["M_beta"],
    }

    M = graph_parameters["M"]
    gamma = graph_parameters["gamma"]
    M_beta = graph_parameters["M_beta"]

    if M < 2 or gamma < 1:
        raise ValueError("Invalid ACORN graph parameters")

    if not 1 <= M_beta <= 2 * M * gamma:
        raise ValueError("Invalid ACORN M_beta")

    plan = []
    generated_keys = set()

    for filter_id in section["filters"]:

        if filter_id not in data.masks:
            raise ValueError(
                f"Unknown filter: {filter_id}"
            )

        for ef_search in section["ef_search_values"]:

            if ef_search < data.k:
                raise ValueError("ef_search below k")

            overrides = {
                **graph_parameters,
                "ef_search": ef_search,
            }

            parameters = resolve_parameters(
                data,
                "acorn",
                overrides,
            )

            parameter_id = make_parameter_id(
                "acorn",
                parameters,
            )

            key = (
                "acorn",
                filter_id,
                parameter_id,
            )

            if key in generated_keys:
                raise ValueError(
                    f"Duplicate confirmation candidate: {key}"
                )

            generated_keys.add(key)

            if key in existing_keys:
                continue

            plan.append({
                "strategy": "acorn",
                "filter_id": filter_id,
                "parameter_id": parameter_id,
                "overrides": overrides,
                "refinement_group": "graph_consistency",
            })

    validate_no_overlap(
        previous_summary,
        plan,
    )

    return plan


def load_previous_summary(
    data,
    summary_dir: Path,
) -> pd.DataFrame:
    """Load the combined Stage A and B results."""

    path = (
        summary_dir
        / "combined_parameter_tuning_summary.csv"
    )

    summary = pd.read_csv(path)

    if summary.empty:
        raise ValueError("Empty previous tuning summary")

    if summary.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate previous configurations"
        )

    if set(summary["tuning_stage"]) != {"A", "B"}:
        raise ValueError(
            "Expected Stage A and B results"
        )

    if set(summary["split"]) != {"tuning"}:
        raise ValueError("Unexpected query split")

    expected_queries = len(data.tuning_ids)

    expected_searches = (
        expected_queries
        * data.config["benchmark"]["repetitions"]
    )

    if not (
        summary["num_queries"] == expected_queries
    ).all():
        raise ValueError("Incorrect tuning query count")

    if not (
        summary["num_searches"] == expected_searches
    ).all():
        raise ValueError("Incorrect search count")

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
            "Incomplete previous workload coverage"
        )

    return summary


def combine_confirmation_summaries(
    previous_summary: pd.DataFrame,
    confirmation_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Combine all three tuning stages."""

    confirmation = confirmation_summary.copy()

    confirmation["tuning_stage"] = "C"

    combined = pd.concat(
        [previous_summary, confirmation],
        ignore_index=True,
    )

    if combined.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate combined configurations"
        )

    return combined


def evaluate_acorn_graphs(
    combined_summary: pd.DataFrame,
    filter_ids,
    target_recall: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate ACORN graphs using consistent construction
    parameters across all filter conditions.
    """

    acorn = combined_summary[
        combined_summary["strategy"] == "acorn"
    ].copy()

    graph_columns = [
        "M",
        "gamma",
        "M_beta",
    ]

    expected_filters = set(filter_ids)

    graph_records = []
    selected_frames = []

    for graph_values, candidates in acorn.groupby(
        graph_columns
    ):

        # Only compare graphs tested on every workload.
        if set(candidates["filter_id"]) != expected_filters:
            continue

        M, gamma, M_beta = map(int, graph_values)

        graph_id = (
            f"acorn_m{M}_g{gamma}_b{M_beta}"
        )

        selected = select_best_parameters(
            candidates,
            target_recall=target_recall,
        ).copy()

        if len(selected) != len(expected_filters):
            raise RuntimeError(
                f"Incomplete graph selection: {graph_id}"
            )

        selected["graph_id"] = graph_id

        selected_frames.append(selected)

        num_meeting_target = int(
            selected["meets_target_recall"].sum()
        )

        graph_records.append({
            "graph_id": graph_id,
            "M": M,
            "gamma": gamma,
            "M_beta": M_beta,
            "num_filters": len(selected),
            "num_meeting_target": num_meeting_target,
            "all_meet_target": (
                num_meeting_target == len(expected_filters)
            ),
            "mean_recall": (
                selected["mean_recall"].mean()
            ),
            "min_workload_mean_recall": (
                selected["mean_recall"].min()
            ),
            "mean_latency_ms": (
                selected["mean_latency_ms"].mean()
            ),
            "mean_failure_rate": (
                selected["failure_rate"].mean()
            ),
        })

    if not graph_records:
        raise RuntimeError(
            "No ACORN graph has complete workload coverage"
        )

    graph_summary = pd.DataFrame(graph_records)

    graph_summary = graph_summary.sort_values(
        [
            "num_meeting_target",
            "mean_latency_ms",
            "graph_id",
        ],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    graph_selections = pd.concat(
        selected_frames,
        ignore_index=True,
    )

    return graph_summary, graph_selections


def select_consistent_parameters(
    combined_summary: pd.DataFrame,
    graph_selections: pd.DataFrame,
    graph_id: str,
    target_recall: float,
) -> pd.DataFrame:
    """Select parameters using one common ACORN graph."""

    non_acorn = combined_summary[
        combined_summary["strategy"] != "acorn"
    ]

    selected_non_acorn = select_best_parameters(
        non_acorn,
        target_recall=target_recall,
    )

    selected_acorn = graph_selections[
        graph_selections["graph_id"] == graph_id
    ].copy()

    if selected_acorn.empty:
        raise ValueError(
            f"Unknown graph: {graph_id}"
        )

    selected = pd.concat(
        [selected_non_acorn, selected_acorn],
        ignore_index=True,
    )

    if selected.duplicated(
        ["strategy", "filter_id"]
    ).any():
        raise RuntimeError(
            "Duplicate selected workloads"
        )

    return selected.sort_values(
        ["strategy", "filter_id"]
    ).reset_index(drop=True)


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate consistent ACORN graphs"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Display plan without executing searches",
    )

    args = parser.parse_args()

    data = load_benchmark_data()

    raw_dir = (
        ROOT / data.config["output"]["raw_results"]
    )

    summary_root = (
        ROOT
        / data.config["output"]["summaries"]
    )

    summary_dir = summary_root / "tuning"
    

    previous_summary = load_previous_summary(
        data,
        summary_dir,
    )

    plan = build_confirmation_plan(
        data,
        previous_summary,
    )

    print("Experimental artifacts loaded successfully.")
    print(f"Tuning queries: {len(data.tuning_ids)}")
    print(f"Held-out queries: {len(data.evaluation_ids)}")

    print(
        f"Previously evaluated configurations: "
        f"{len(previous_summary)}"
    )

    print_tuning_plan(data, plan)

    if args.dry_run:
        print(
            "\nDry run complete. No searches executed."
        )
        return

    if not plan:
        raise RuntimeError(
            "No new confirmation configurations"
        )

    results, runtime_summary = execute_tuning_plan(
        data,
        plan,
    )

    query_summary, configuration_summary = (
        summarize_refinement(
            data,
            plan,
            results,
            runtime_summary,
        )
    )

    # summarize_refinement assigns Stage B labels.
    # Replace them with Stage C for this experiment.
    query_summary["tuning_stage"] = "C"
    configuration_summary["tuning_stage"] = "C"

    combined_summary = combine_confirmation_summaries(
        previous_summary,
        configuration_summary,
    )

    target_recall = data.config["search"][
        "target_recall"
    ]

    graph_summary, graph_selections = (
        evaluate_acorn_graphs(
            combined_summary,
            filter_ids=data.masks.keys(),
            target_recall=target_recall,
        )
    )

    recommended_graph = graph_summary.iloc[0][
        "graph_id"
    ]

    selected = select_consistent_parameters(
        combined_summary,
        graph_selections,
        graph_id=recommended_graph,
        target_recall=target_recall,
    )

    expected_pairs = {
        (strategy, filter_id)
        for strategy in data.config["strategies"]
        for filter_id in data.masks
    }

    actual_pairs = set(
        selected[
            ["strategy", "filter_id"]
        ].itertuples(index=False, name=None)
    )

    if actual_pairs != expected_pairs:
        raise RuntimeError(
            "Incomplete final candidate coverage"
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        raw_dir / "parameter_confirmation.csv",
        index=False,
    )

    query_summary.to_csv(
        summary_dir / "parameter_confirmation_queries.csv",
        index=False,
    )

    configuration_summary.to_csv(
        summary_dir / "parameter_confirmation_summary.csv",
        index=False,
    )

    combined_summary.to_csv(
        summary_dir / "all_parameter_tuning_summary.csv",
        index=False,
    )

    graph_summary.to_csv(
        summary_dir / "acorn_graph_comparison.csv",
        index=False,
    )

    graph_selections.to_csv(
        summary_dir / "acorn_graph_selected_parameters.csv",
        index=False,
    )

    selected.to_csv(
        summary_root / "consistent_selected_parameters.csv",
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

    print("\nStage C configuration results:")

    print(
        configuration_summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nACORN graph comparison:")

    print(
        graph_summary.round(4).to_string(index=False)
    )

    print(
        f"\nRecommended common graph: "
        f"{recommended_graph}"
    )

    print("\nConsistent selected parameter settings:")

    print(
        selected[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nConfirmation validation checks:")

    print(f"Measured searches: {len(results)}")
    print(f"Query-level records: {len(query_summary)}")

    print(
        f"New configurations: "
        f"{len(configuration_summary)}"
    )

    print(
        f"Combined configurations: "
        f"{len(combined_summary)}"
    )

    print(f"Configurations selected: {len(selected)}")

    print("Held-out queries searched: 0")
    print("Complete measurement coverage: True")

    print(
        "Selected configurations meeting recall target: "
        f"{int(selected['meets_target_recall'].sum())}"
        f"/{len(selected)}"
    )

    print("\nConfiguration runtime by strategy (seconds):")

    print(
        runtime_summary.groupby("strategy")[
            "configuration_runtime_seconds"
        ].agg(["count", "mean", "sum"])
        .round(2)
        .to_string()
    )

    print("\nGraph consistency evaluation complete.")
    print("Stage A and B results preserved.")
    print("Final parameters have not been frozen.")


if __name__ == "__main__":
    main()
