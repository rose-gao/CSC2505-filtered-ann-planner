
from pathlib import Path
import argparse
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

from src.benchmark import (
    load_benchmark_data,
    resolve_parameters,
    make_parameter_id,
)

from src.metrics import (
    summarize_query_results,
    summarize_configuration_results,
)

from src.tuning import attach_configuration_metadata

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


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_selected_parameters(data, summary_dir):

    path = (
        summary_dir
        / "consistent_selected_parameters.csv"
    )

    selected = pd.read_csv(path)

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
        raise ValueError("Incomplete selected workload coverage")

    if selected.duplicated(
        ["strategy", "filter_id"]
    ).any():
        raise ValueError("Duplicate selected workloads")

    if set(selected["split"]) != {"tuning"}:
        raise ValueError("Unexpected query split")

    if not (
        selected["num_queries"] == len(data.tuning_ids)
    ).all():
        raise ValueError("Incorrect tuning query count")

    return selected


def build_freeze_plan(data, selected):

    plan = []

    for row in selected.to_dict("records"):

        strategy = row["strategy"]
        filter_id = row["filter_id"]

        if strategy == "prefilter":

            overrides = {}

        elif strategy == "postfilter":

            overrides = {
                key: int(row[key])
                for key in [
                    "M",
                    "ef_construction",
                    "ef_search",
                    "candidate_count",
                ]
            }

            if overrides["M"] != 32:
                raise ValueError("Unexpected HNSW M")

            if overrides["ef_construction"] != 200:
                raise ValueError("Unexpected HNSW efConstruction")

            if not (
                data.k
                <= overrides["candidate_count"]
                <= len(data.vectors)
            ):
                raise ValueError("Invalid candidate count")

            if (
                overrides["ef_search"]
                < overrides["candidate_count"]
            ):
                raise ValueError("Invalid HNSW efSearch")

        elif strategy == "acorn":

            overrides = {
                key: int(row[key])
                for key in [
                    "M",
                    "gamma",
                    "M_beta",
                    "ef_search",
                ]
            }

            expected_graph = {
                "M": 32,
                "gamma": 12,
                "M_beta": 32,
            }

            for key, value in expected_graph.items():

                if overrides[key] != value:
                    raise ValueError(
                        f"Inconsistent ACORN graph: {key}"
                    )

            if overrides["ef_search"] < data.k:
                raise ValueError("Invalid ACORN efSearch")

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        parameters = resolve_parameters(
            data,
            strategy,
            overrides,
        )

        parameter_id = make_parameter_id(
            strategy,
            parameters,
        )

        if parameter_id != row["parameter_id"]:
            raise ValueError("Parameter identifier mismatch")

        plan.append({
            "strategy": strategy,
            "filter_id": filter_id,
            "parameter_id": parameter_id,
            "overrides": overrides,
        })

    return plan


def validate_confirmation_summary(
    data,
    plan,
    summary,
):

    expected_keys = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
        )
        for item in plan
    }

    actual_keys = set(
        summary[KEY_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    )

    if expected_keys != actual_keys:
        raise ValueError("Confirmation coverage mismatch")

    if summary.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate confirmation records")

    if set(summary["split"]) != {"tuning"}:
        raise ValueError("Incorrect confirmation split")

    expected_queries = len(data.tuning_ids)

    expected_searches = (
        expected_queries
        * data.config["benchmark"]["repetitions"]
    )

    if not (
        summary["num_queries"] == expected_queries
    ).all():
        raise ValueError("Incorrect query count")

    if not (
        summary["num_searches"] == expected_searches
    ).all():
        raise ValueError("Incorrect search count")

    recall = summary["mean_recall"].to_numpy()
    latency = summary["mean_latency_ms"].to_numpy()

    if not np.isfinite(recall).all():
        raise ValueError("Non-finite recall")

    if not ((recall >= 0) & (recall <= 1)).all():
        raise ValueError("Invalid recall")

    if not (
        np.isfinite(latency).all()
        and (latency > 0).all()
    ):
        raise ValueError("Invalid latency")

    prefilter = summary[
        summary["strategy"] == "prefilter"
    ]

    if not (prefilter["mean_recall"] == 1.0).all():
        raise RuntimeError("Prefilter recall below 100%")

    if not (prefilter["failure_rate"] == 0.0).all():
        raise RuntimeError("Prefilter returned too few results")


def run_confirmation(
    data,
    plan,
    raw_dir,
    summary_dir,
):

    results, runtime_summary = execute_tuning_plan(
        data,
        plan,
    )

    validate_tuning_results(
        data,
        plan,
        results,
    )

    target = data.config["search"]["target_recall"]

    query_summary = summarize_query_results(results)

    summary = summarize_configuration_results(
        results,
        target_recall=target,
    )

    query_summary = attach_configuration_metadata(
        query_summary,
        results,
    )

    summary = attach_configuration_metadata(
        summary,
        results,
    )

    summary = summary.merge(
        runtime_summary,
        on=KEY_COLUMNS,
        validate="one_to_one",
    )

    validate_confirmation_summary(
        data,
        plan,
        summary,
    )

    expected_query_rows = (
        len(plan) * len(data.tuning_ids)
    )

    if len(query_summary) != expected_query_rows:
        raise RuntimeError("Incomplete query summary")

    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    
    tuning_summary_dir = summary_dir / "tuning"

    tuning_summary_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        raw_dir / "final_parameter_validation.csv",
        index=False,
    )

    query_summary.to_csv(
        tuning_summary_dir / "final_parameter_validation_queries.csv",
        index=False,
    )

    summary.to_csv(
        summary_dir / "final_parameter_validation_summary.csv",
        index=False,
    )

    return summary


def freeze_parameters(
    data,
    plan,
    selected,
    summary,
    output_path,
    raw_path,
    summary_path,
    selected_path,
):

    validate_confirmation_summary(
        data,
        plan,
        summary,
    )

    target = float(
        data.config["search"]["target_recall"]
    )

    confirmed_lookup = summary.set_index(
        KEY_COLUMNS,
        verify_integrity=True,
    )

    selected_lookup = selected.set_index(
        KEY_COLUMNS,
        verify_integrity=True,
    )

    document = {
        "status": "frozen",
        "selection_scope": "per_filter",
        "selection_objective": "minimize_mean_latency",
        "target_recall": target,
        "selection_split": "tuning",
        "num_tuning_queries": len(data.tuning_ids),
        "tuning_query_ids": [
            int(q) for q in data.tuning_ids
        ],
        "num_evaluation_queries": len(data.evaluation_ids),
        "acorn_graph_policy": "common_graph_parameters",
        "acorn_graph_parameters": {
            "M": 32,
            "gamma": 12,
            "M_beta": 32,
        },
        "selection_source": (
            "results/summaries/"
            "consistent_selected_parameters.csv"
        ),
        "confirmation_source": (
            "results/summaries/"
            "final_parameter_validation_summary.csv"
        ),
        "provenance": {
            "selection_sha256": file_sha256(selected_path),
            "confirmation_raw_sha256": file_sha256(raw_path),
            "confirmation_summary_sha256": file_sha256(
                summary_path
            ),
            "experiment_config_sha256": file_sha256(
                ROOT / "configs" / "experiment.yaml"
            ),
        },
        "frozen_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "configurations": {},
    }

    for item in plan:

        strategy = item["strategy"]
        filter_id = item["filter_id"]
        parameter_id = item["parameter_id"]

        key = (
            strategy,
            filter_id,
            parameter_id,
        )

        confirmed = confirmed_lookup.loc[key]
        original = selected_lookup.loc[key]

        parameters = resolve_parameters(
            data,
            strategy,
            item["overrides"],
        )

        recall = float(confirmed["mean_recall"])

        record = {
            "parameter_id": parameter_id,
            "parameters": parameters,
            "tuning_mean_recall": recall,
            "tuning_mean_latency_ms": float(
                confirmed["mean_latency_ms"]
            ),
            "tuning_p95_latency_ms": float(
                confirmed["p95_latency_ms"]
            ),
            "tuning_failure_rate": float(
                confirmed["failure_rate"]
            ),
            "meets_target_recall": recall >= target,
            "selection_reason": str(
                original["selection_reason"]
            ),
            "original_selection_mean_recall": float(
                original["mean_recall"]
            ),
            "original_selection_mean_latency_ms": float(
                original["mean_latency_ms"]
            ),
        }

        document["configurations"].setdefault(
            strategy,
            {},
        )[filter_id] = record

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Write atomically to avoid a partially written YAML.
    temporary_path = output_path.with_suffix(".yaml.tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(
            document,
            file,
            sort_keys=False,
        )

    temporary_path.replace(output_path)

    return document


def main():

    parser = argparse.ArgumentParser(
        description="Confirm and freeze selected parameters"
    )

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    modes.add_argument(
        "--dry-run",
        action="store_true",
    )

    modes.add_argument(
        "--confirm",
        action="store_true",
    )

    modes.add_argument(
        "--freeze",
        action="store_true",
    )

    args = parser.parse_args()

    data = load_benchmark_data()

    raw_dir = (
        ROOT / data.config["output"]["raw_results"]
    )

    summary_dir = (
        ROOT / data.config["output"]["summaries"]
    )

    output_path = (
        ROOT / "configs" / "tuned_parameters.yaml"
    )

    selected_path = (
        summary_dir / "consistent_selected_parameters.csv"
    )

    raw_path = (
        raw_dir / "final_parameter_validation.csv"
    )

    summary_path = (
        summary_dir / "final_parameter_validation_summary.csv"
    )

    selected = load_selected_parameters(
        data,
        summary_dir,
    )

    plan = build_freeze_plan(
        data,
        selected,
    )

    print_tuning_plan(data, plan)

    if args.dry_run:
        print("\nDry run complete.")
        return

    if output_path.exists():

        with output_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            existing = yaml.safe_load(file)

        if existing.get("status") == "frozen":
            raise RuntimeError(
                "Parameters are already frozen. "
                "Refusing to overwrite them."
            )

    if args.confirm:

        summary = run_confirmation(
            data,
            plan,
            raw_dir,
            summary_dir,
        )

        print("\nFinal confirmation results:")

        columns = [
            "strategy",
            "filter_id",
            "parameter_id",
            "mean_recall",
            "mean_latency_ms",
            "p95_latency_ms",
            "failure_rate",
            "meets_target_recall",
        ]

        print(
            summary[columns]
            .round(4)
            .to_string(index=False)
        )

        print("\nValidation checks:")
        print(f"Configurations: {len(summary)}")

        print(
            f"Measured searches: "
            f"{int(summary['num_searches'].sum())}"
        )

        print(
            "Configurations meeting target: "
            f"{int(summary['meets_target_recall'].sum())}"
            f"/{len(summary)}"
        )

        print("Held-out queries searched: 0")
        print("Complete measurement coverage: True")
        print("Parameters have not been frozen.")

    elif args.freeze:

        # Revalidate raw evidence before freezing.
        results = pd.read_csv(raw_path)

        validate_tuning_results(
            data,
            plan,
            results,
        )

        summary = pd.read_csv(summary_path)

        recomputed = summarize_configuration_results(
            results,
            target_recall=data.config["search"][
                "target_recall"
            ],
        )

        columns = KEY_COLUMNS + [
            "num_queries",
            "num_searches",
            "mean_recall",
            "mean_latency_ms",
            "p95_latency_ms",
            "failure_rate",
        ]

        pd.testing.assert_frame_equal(
            summary[columns]
            .sort_values(KEY_COLUMNS)
            .reset_index(drop=True),

            recomputed[columns]
            .sort_values(KEY_COLUMNS)
            .reset_index(drop=True),

            check_dtype=False,
            rtol=1e-9,
            atol=1e-12,
        )

        freeze_parameters(
            data,
            plan,
            selected,
            summary,
            output_path,
            raw_path,
            summary_path,
            selected_path,
        )

        print("\nParameters successfully frozen.")
        print(f"Output: {output_path}")
        print("Held-out queries searched: 0")


if __name__ == "__main__":
    main()
