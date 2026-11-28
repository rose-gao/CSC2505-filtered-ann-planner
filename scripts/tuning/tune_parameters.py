
from pathlib import Path
from time import perf_counter
import argparse

import pandas as pd
import yaml

from src.benchmark import (
    load_benchmark_data,
    run_configuration,
    resolve_parameters,
    make_parameter_id,
)

from src.metrics import (
    summarize_query_results,
    summarize_configuration_results,
)

from src.tuning import (
    generate_parameter_candidates,
    select_best_parameters,
    attach_configuration_metadata,
)


ROOT = Path(__file__).resolve().parents[2]


def build_tuning_plan(data) -> list[dict]:
    """Construct the complete initial tuning workload."""

    plan = []

    for strategy_name in data.config["strategies"]:

        candidates = generate_parameter_candidates(
            data,
            strategy_name,
        )

        for filter_id in data.masks:

            for overrides in candidates:

                parameters = resolve_parameters(
                    data,
                    strategy_name,
                    overrides,
                )

                parameter_id = make_parameter_id(
                    strategy_name,
                    parameters,
                )

                plan.append({
                    "strategy": strategy_name,
                    "filter_id": filter_id,
                    "parameter_id": parameter_id,
                    "overrides": overrides,
                })

    keys = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
        )
        for item in plan
    }

    if len(keys) != len(plan):
        raise RuntimeError(
            "Duplicate configurations in tuning plan"
        )

    return plan


def print_tuning_plan(data, plan):

    repetitions = data.config["benchmark"]["repetitions"]
    warmup = data.config["benchmark"]["warmup_queries"]

    print("\nTuning plan:")

    for strategy_name in data.config["strategies"]:

        count = sum(
            item["strategy"] == strategy_name
            for item in plan
        )

        print(f"  {strategy_name}: {count} configurations")

    print(f"Total configurations: {len(plan)}")

    print(
        f"Measured searches: "
        f"{len(plan) * len(data.tuning_ids) * repetitions}"
    )

    print(
        f"Warmup searches: {len(plan) * warmup}"
    )


# =====================================================
# Execute tuning configurations
# =====================================================

def execute_tuning_plan(data, plan):

    frames = []
    runtime_rows = []

    start_time = perf_counter()

    repetitions = data.config["benchmark"]["repetitions"]

    expected_rows = (
        len(data.tuning_ids) * repetitions
    )

    for index, item in enumerate(plan, start=1):

        print(
            f"\n[{index}/{len(plan)}] "
            f"{item['strategy']} / "
            f"{item['filter_id']} / "
            f"{item['parameter_id']}",
            flush=True,
        )

        configuration_start = perf_counter()

        results = run_configuration(
            data=data,
            strategy_name=item["strategy"],
            filter_id=item["filter_id"],
            split="tuning",
            parameter_overrides=item["overrides"],
        )

        runtime_seconds = (
            perf_counter() - configuration_start
        )

        if len(results) != expected_rows:
            raise RuntimeError(
                "Unexpected configuration measurement count"
            )

        if set(results["parameter_id"]) != {
            item["parameter_id"]
        }:
            raise RuntimeError(
                "Unexpected parameter identifier"
            )

        if set(results["strategy"]) != {item["strategy"]}:
            raise RuntimeError("Unexpected strategy")

        if set(results["filter_id"]) != {item["filter_id"]}:
            raise RuntimeError("Unexpected filter")

        frames.append(results)

        runtime_rows.append({
            "strategy": item["strategy"],
            "filter_id": item["filter_id"],
            "parameter_id": item["parameter_id"],
            "configuration_runtime_seconds": runtime_seconds,
        })

        print(
            f"  Mean recall: "
            f"{results['recall_at_k'].mean():.4f}"
        )

        print(
            f"  Mean latency (ms): "
            f"{results['latency_ms'].mean():.4f}"
        )

        print(
            f"  Failure rate: "
            f"{results['failure'].mean():.4f}"
        )

        print(
            f"  Configuration runtime (s): "
            f"{runtime_seconds:.2f}"
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    runtime_summary = pd.DataFrame(runtime_rows)

    total_runtime = perf_counter() - start_time

    print(
        f"\nTotal tuning runtime: "
        f"{total_runtime:.2f} seconds"
    )

    return combined, runtime_summary


# =====================================================
# Validate experimental coverage
# =====================================================

def validate_tuning_results(data, plan, results):

    repetitions = data.config["benchmark"]["repetitions"]

    expected_count = (
        len(plan)
        * len(data.tuning_ids)
        * repetitions
    )

    if len(results) != expected_count:
        raise RuntimeError(
            "Unexpected total tuning measurement count"
        )

    if set(results["split"]) != {"tuning"}:
        raise RuntimeError("Unexpected query split")

    if set(results["query_id"]) != set(data.tuning_ids):
        raise RuntimeError("Incorrect tuning query coverage")

    if set(results["query_id"]) & set(data.evaluation_ids):
        raise RuntimeError("Held-out query leakage")

    key_columns = [
        "strategy",
        "filter_id",
        "parameter_id",
        "query_id",
        "repetition",
    ]

    if results.duplicated(key_columns).any():
        raise RuntimeError("Duplicate tuning measurements")

    expected_keys = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
            int(query_id),
            repetition,
        )
        for item in plan
        for query_id in data.tuning_ids
        for repetition in range(repetitions)
    }

    actual_keys = set(
        results[key_columns].itertuples(
            index=False,
            name=None,
        )
    )

    if actual_keys != expected_keys:
        raise RuntimeError(
            "Incomplete tuning measurement coverage"
        )


# =====================================================
# Save provisional selected parameters
# =====================================================

def save_selected_parameters(
    data,
    plan,
    selected,
    output_path: Path,
):

    candidate_lookup = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
        ): item["overrides"]
        for item in plan
    }

    document = {
        "status": "provisional",
        "selection_scope": "per_filter",
        "selection_objective": "minimize_mean_latency",
        "target_recall": float(
            data.config["search"]["target_recall"]
        ),
        "selection_split": "tuning",
        "num_tuning_queries": len(data.tuning_ids),
        "tuning_query_ids": [
            int(query_id)
            for query_id in data.tuning_ids
        ],
        "configurations": {},
    }

    for row in selected.itertuples(index=False):

        key = (
            row.strategy,
            row.filter_id,
            row.parameter_id,
        )

        overrides = candidate_lookup[key]

        parameters = resolve_parameters(
            data,
            row.strategy,
            overrides,
        )

        document["configurations"].setdefault(
            row.strategy,
            {},
        )

        document["configurations"][row.strategy][
            row.filter_id
        ] = {
            "parameter_id": row.parameter_id,
            "parameters": parameters,
            "tuning_mean_recall": float(row.mean_recall),
            "tuning_mean_latency_ms": float(
                row.mean_latency_ms
            ),
            "meets_target_recall": bool(
                row.meets_target_recall
            ),
            "selection_reason": row.selection_reason,
        }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:

        yaml.safe_dump(
            document,
            file,
            sort_keys=False,
        )


# =====================================================
# Main execution
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="Tune filtered ANN search strategies"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Display the tuning plan without searching",
    )

    args = parser.parse_args()

    data = load_benchmark_data()

    print("Experimental artifacts loaded successfully.")
    print(f"Tuning queries: {len(data.tuning_ids)}")
    print(f"Held-out queries: {len(data.evaluation_ids)}")

    selection_config = data.config["tuning"]["selection"]

    expected_selection = {
        "objective": "minimize_mean_latency",
        "scope": "per_filter",
        "fallback": "maximize_recall",
    }

    if selection_config != expected_selection:
        raise ValueError("Unsupported selection policy")

    plan = build_tuning_plan(data)

    print_tuning_plan(data, plan)

    if args.dry_run:
        print("\nDry run complete. No searches executed.")
        return

    results, runtime_summary = execute_tuning_plan(
        data,
        plan,
    )

    validate_tuning_results(
        data,
        plan,
        results,
    )

    target_recall = data.config["search"]["target_recall"]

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

    configuration_summary = configuration_summary.merge(
        runtime_summary,
        on=[
            "strategy",
            "filter_id",
            "parameter_id",
        ],
        validate="one_to_one",
    )

    if len(configuration_summary) != len(plan):
        raise RuntimeError(
            "Unexpected tuning configuration count"
        )

    expected_query_rows = (
        len(plan) * len(data.tuning_ids)
    )

    if len(query_summary) != expected_query_rows:
        raise RuntimeError(
            "Unexpected query summary count"
        )

    if not (
        query_summary["num_repetitions"]
        == data.config["benchmark"]["repetitions"]
    ).all():
        raise RuntimeError(
            "Incomplete repetition coverage"
        )

    selected = select_best_parameters(
        configuration_summary,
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

    # Save tuning results separately from validation
    # and final held-out evaluation results.
    raw_dir = ROOT / data.config["output"]["raw_results"]

    summary_dir = (
        ROOT / data.config["output"]["summaries"] / "tuning"
    )

    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        raw_dir / "parameter_tuning.csv",
        index=False,
    )

    query_summary.to_csv(
        summary_dir / "parameter_tuning_queries.csv",
        index=False,
    )

    configuration_summary.to_csv(
        summary_dir / "parameter_tuning_summary.csv",
        index=False,
    )

    selected.to_csv(
        summary_dir / "selected_parameters.csv",
        index=False,
    )

    save_selected_parameters(
        data=data,
        plan=plan,
        selected=selected,
        output_path=(
            ROOT / "configs" / "tuned_parameters.yaml"
        ),
    )

    display_columns = [
        "strategy",
        "filter_id",
        "parameter_id",
        "mean_recall",
        "mean_latency_ms",
        "failure_rate",
        "meets_target_recall",
        "num_qualifying_candidates",
    ]

    print("\nSelected parameter settings:")

    print(
        selected[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nTuning validation checks:")
    print(f"Measured searches: {len(results)}")
    print(f"Query-level records: {len(query_summary)}")
    print(f"Configurations evaluated: {len(plan)}")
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

    print("\nInitial parameter tuning complete.")
    print("Selected parameters remain provisional.")


if __name__ == "__main__":
    main()
