
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import argparse
import hashlib
import json
import platform
import sys

import faiss
import numpy as np
import pandas as pd
import yaml

from src.benchmark import (
    load_benchmark_data,
    resolve_parameters,
    make_parameter_id,
    run_configuration,
)

from src.metrics import (
    summarize_query_results,
    summarize_configuration_results,
)

from src.tuning import attach_configuration_metadata


ROOT = Path(__file__).resolve().parents[1]

KEY_COLUMNS = [
    "strategy",
    "filter_id",
    "parameter_id",
]

MEASUREMENT_KEYS = KEY_COLUMNS + [
    "query_id",
    "repetition",
]

QUERY_KEYS = KEY_COLUMNS + [
    "query_id",
]


def file_sha256(path: Path) -> str:
    """Calculate a file's SHA-256 checksum."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_frozen_parameters(path: Path) -> dict:
    """Load the finalized parameter configuration."""

    with path.open("r", encoding="utf-8") as file:
        document = yaml.safe_load(file)

    if not isinstance(document, dict):
        raise ValueError("Invalid parameter document")

    if document.get("status") != "frozen":
        raise ValueError(
            "Parameters must be frozen before evaluation"
        )

    return document


def verify_provenance(
    frozen: dict,
    config_path: Path,
    raw_dir: Path,
    summary_dir: Path,
):
    """Verify that the original tuning evidence is unchanged."""

    expected_files = {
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

    provenance = frozen["provenance"]

    for key, path in expected_files.items():

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_hash = file_sha256(path)

        if actual_hash != provenance.get(key):
            raise RuntimeError(
                f"Frozen provenance mismatch: {path}"
            )


def validate_frozen_parameters(data, frozen: dict):
    """Validate frozen settings against the experiment."""

    if frozen["selection_split"] != "tuning":
        raise ValueError("Unexpected selection split")

    if frozen["selection_scope"] != "per_filter":
        raise ValueError("Unexpected selection scope")

    if (
        frozen["selection_objective"]
        != "minimize_mean_latency"
    ):
        raise ValueError("Unexpected selection objective")

    target = float(
        data.config["search"]["target_recall"]
    )

    if frozen["target_recall"] != target:
        raise ValueError("Recall target mismatch")

    if frozen["num_tuning_queries"] != len(data.tuning_ids):
        raise ValueError("Tuning query count mismatch")

    if (
        frozen["num_evaluation_queries"]
        != len(data.evaluation_ids)
    ):
        raise ValueError("Evaluation query count mismatch")

    if frozen["tuning_query_ids"] != [
        int(q) for q in data.tuning_ids
    ]:
        raise ValueError("Tuning query IDs have changed")

    if (
        frozen["acorn_graph_policy"]
        != "common_graph_parameters"
    ):
        raise ValueError("Unexpected ACORN graph policy")

    expected_graph = {
        "M": 32,
        "gamma": 12,
        "M_beta": 32,
    }

    if frozen["acorn_graph_parameters"] != expected_graph:
        raise ValueError("ACORN graph parameters changed")

    configurations = frozen["configurations"]

    if set(configurations) != set(
        data.config["strategies"]
    ):
        raise ValueError("Frozen strategy coverage mismatch")

    for strategy, filters in configurations.items():

        if set(filters) != set(data.masks):
            raise ValueError(
                f"Incomplete frozen filters: {strategy}"
            )

        for filter_id, record in filters.items():

            parameters = record["parameters"]

            resolved = resolve_parameters(
                data,
                strategy,
                parameters,
            )

            if resolved != parameters:
                raise ValueError(
                    "Incomplete frozen parameters"
                )

            expected_id = make_parameter_id(
                strategy,
                parameters,
            )

            if record["parameter_id"] != expected_id:
                raise ValueError(
                    "Frozen parameter identifier mismatch"
                )

            if strategy == "prefilter":

                if parameters["backend"] != "numpy":
                    raise ValueError(
                        "Unexpected prefilter backend"
                    )

            elif strategy == "postfilter":

                if parameters["M"] != 32:
                    raise ValueError("Unexpected HNSW M")

                if parameters["ef_construction"] != 200:
                    raise ValueError(
                        "Unexpected HNSW efConstruction"
                    )

                if not (
                    data.k
                    <= parameters["candidate_count"]
                    <= len(data.vectors)
                ):
                    raise ValueError(
                        "Invalid postfilter candidate count"
                    )

                if (
                    parameters["ef_search"]
                    < parameters["candidate_count"]
                ):
                    raise ValueError(
                        "Invalid postfilter efSearch"
                    )

            elif strategy == "acorn":

                for key, value in expected_graph.items():

                    if parameters[key] != value:
                        raise ValueError(
                            f"Inconsistent ACORN graph: {key}"
                        )

                if parameters["ef_search"] < data.k:
                    raise ValueError(
                        "Invalid ACORN efSearch"
                    )

            else:
                raise ValueError(
                    f"Unknown strategy: {strategy}"
                )


def build_evaluation_plan(data, frozen: dict) -> list[dict]:
    """Create one evaluation task per frozen configuration."""

    validate_frozen_parameters(data, frozen)

    plan = []

    for strategy in sorted(data.config["strategies"]):

        for filter_id in sorted(data.masks):

            record = frozen["configurations"][
                strategy
            ][filter_id]

            plan.append({
                "strategy": strategy,
                "filter_id": filter_id,
                "parameter_id": record["parameter_id"],
                "parameters": record["parameters"].copy(),
            })

    return plan


def print_evaluation_plan(data, plan):

    repetitions = data.config["benchmark"]["repetitions"]
    warmup = data.config["benchmark"]["warmup_queries"]

    print("\nEvaluation plan:")

    for strategy in data.config["strategies"]:

        count = sum(
            item["strategy"] == strategy
            for item in plan
        )

        print(
            f"  {strategy}: {count} configurations"
        )

    print(f"Total configurations: {len(plan)}")

    print(
        f"Evaluation queries: "
        f"{len(data.evaluation_ids)}"
    )

    print(
        f"Measured searches: "
        f"{len(plan) * len(data.evaluation_ids) * repetitions}"
    )

    print(
        f"Warmup searches: "
        f"{len(plan) * warmup}"
    )


def execute_evaluation_plan(data, plan):
    """Execute every frozen configuration on held-out queries."""

    measurement_frames = []
    runtime_records = []

    start = perf_counter()

    for index, item in enumerate(plan, start=1):

        strategy = item["strategy"]
        filter_id = item["filter_id"]
        parameter_id = item["parameter_id"]

        print(
            f"\n[{index}/{len(plan)}] "
            f"{strategy} / {filter_id} / {parameter_id}"
        )

        configuration_start = perf_counter()

        results = run_configuration(
            data=data,
            strategy_name=strategy,
            filter_id=filter_id,
            split="evaluation",
            parameter_overrides=item["parameters"],
        )

        runtime = (
            perf_counter() - configuration_start
        )

        for key in KEY_COLUMNS:

            if set(results[key]) != {item[key]}:
                raise RuntimeError(
                    f"Measurement configuration mismatch: {key}"
                )

        measurement_frames.append(results)

        runtime_records.append({
            "strategy": strategy,
            "filter_id": filter_id,
            "parameter_id": parameter_id,
            "configuration_runtime_seconds": runtime,
        })

        print(
            f"  Mean recall: "
            f"{results['recall_at_k'].mean():.4f}"
        )

        print(
            f"  Mean latency: "
            f"{results['latency_ms'].mean():.4f} ms"
        )

        print(
            f"  Failure rate: "
            f"{results['failure'].mean():.4f}"
        )

        print(
            f"  Configuration runtime: "
            f"{runtime:.2f} seconds"
        )

    total_runtime = perf_counter() - start

    print(
        f"\nTotal evaluation runtime: "
        f"{total_runtime:.2f} seconds"
    )

    return (
        pd.concat(
            measurement_frames,
            ignore_index=True,
        ),
        pd.DataFrame(runtime_records),
        total_runtime,
    )


def validate_evaluation_results(data, plan, results):
    """Verify exact held-out measurement coverage."""

    repetitions = data.config["benchmark"]["repetitions"]

    expected_rows = (
        len(plan)
        * len(data.evaluation_ids)
        * repetitions
    )

    if len(results) != expected_rows:
        raise RuntimeError(
            "Incorrect evaluation measurement count"
        )

    if set(results["split"]) != {"evaluation"}:
        raise RuntimeError("Unexpected measurement split")

    actual_query_ids = set(results["query_id"])

    if actual_query_ids != set(data.evaluation_ids):
        raise RuntimeError(
            "Incorrect evaluation query coverage"
        )

    if actual_query_ids.intersection(data.tuning_ids):
        raise RuntimeError(
            "Tuning queries found in evaluation results"
        )

    if results.duplicated(MEASUREMENT_KEYS).any():
        raise RuntimeError(
            "Duplicate evaluation measurements"
        )

    expected_keys = {
        (
            item["strategy"],
            item["filter_id"],
            item["parameter_id"],
            int(query_id),
            repetition,
        )
        for item in plan
        for query_id in data.evaluation_ids
        for repetition in range(repetitions)
    }

    actual_keys = set(
        results[MEASUREMENT_KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    if actual_keys != expected_keys:
        raise RuntimeError(
            "Incomplete evaluation measurement coverage"
        )

    recall = results["recall_at_k"].to_numpy()
    latency = results["latency_ms"].to_numpy()

    if not np.isfinite(recall).all():
        raise RuntimeError("Non-finite recall")

    if not ((recall >= 0) & (recall <= 1)).all():
        raise RuntimeError("Recall outside valid range")

    if not (
        np.isfinite(latency).all()
        and (latency > 0).all()
    ):
        raise RuntimeError("Invalid search latency")

    counts = results["num_results"].to_numpy()

    if not (
        np.isfinite(counts).all()
        and (counts >= 0).all()
        and (counts <= data.k).all()
        and (counts == np.floor(counts)).all()
    ):
        raise RuntimeError("Invalid result count")

    if not (
        results["failure"]
        == (results["num_results"] < data.k)
    ).all():
        raise RuntimeError("Inconsistent failure flags")

    prefilter = results[
        results["strategy"] == "prefilter"
    ]

    if not (prefilter["recall_at_k"] == 1.0).all():
        raise RuntimeError(
            "Exact prefilter recall below 100%"
        )

    if prefilter["failure"].any():
        raise RuntimeError(
            "Exact prefilter returned too few results"
        )


def summarize_evaluation(
    data,
    plan,
    results,
    runtime_summary,
):

    validate_evaluation_results(
        data,
        plan,
        results,
    )

    target = data.config["search"]["target_recall"]

    query_summary = summarize_query_results(results)

    configuration_summary = (
        summarize_configuration_results(
            results,
            target_recall=target,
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

    # Preserve query-specific diagnostic information.
    local_features = results[
        QUERY_KEYS + ["local_selectivity_exact"]
    ].drop_duplicates()

    if local_features.duplicated(QUERY_KEYS).any():
        raise RuntimeError(
            "Inconsistent local selectivity measurements"
        )

    query_summary = query_summary.merge(
        local_features,
        on=QUERY_KEYS,
        how="left",
        validate="one_to_one",
    )

    if query_summary["local_selectivity_exact"].isna().any():
        raise RuntimeError(
            "Missing local selectivity measurements"
        )

    configuration_summary = (
        configuration_summary.merge(
            runtime_summary,
            on=KEY_COLUMNS,
            validate="one_to_one",
        )
    )

    expected_queries = (
        len(plan) * len(data.evaluation_ids)
    )

    if len(query_summary) != expected_queries:
        raise RuntimeError(
            "Incorrect query-level summary count"
        )

    if len(configuration_summary) != len(plan):
        raise RuntimeError(
            "Incorrect configuration summary count"
        )

    repetitions = data.config["benchmark"]["repetitions"]

    if not (
        query_summary["num_repetitions"] == repetitions
    ).all():
        raise RuntimeError(
            "Incorrect query repetition count"
        )

    return query_summary, configuration_summary


def build_workload_reference(
    summary: pd.DataFrame,
    target_recall: float,
) -> pd.DataFrame:
    """
    Identify the fastest qualifying strategy per workload.

    This is a retrospective evaluation reference,
    not a deployable planner.
    """

    records = []

    for filter_id, candidates in summary.groupby(
        "filter_id",
        sort=True,
    ):

        qualifying = candidates[
            candidates["mean_recall"] >= target_recall
        ]

        if qualifying.empty:
            raise RuntimeError(
                f"No qualifying strategy: {filter_id}"
            )

        ranked = qualifying.sort_values(
            [
                "mean_latency_ms",
                "mean_recall",
                "strategy",
            ],
            ascending=[True, False, True],
        )

        winner = ranked.iloc[0].to_dict()

        winner["num_qualifying_strategies"] = len(
            qualifying
        )

        winner["reference_type"] = (
            "retrospective_workload_reference"
        )

        records.append(winner)

    return pd.DataFrame(records)


def write_experiment_manifest(
    data,
    frozen,
    frozen_path,
    config_path,
    output_paths,
    total_runtime,
    manifest_path,
    input_hashes,
):

    manifest = {
        "experiment": data.config["experiment"]["name"],
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "parameter_status": frozen["status"],
        "split": "evaluation",

        "dataset": {
            "num_vectors": len(data.vectors),
            "dimension": data.vectors.shape[1],
            "num_queries": len(data.queries),
            "dtype": str(data.vectors.dtype),
        },

        "evaluation": {
            "num_tuning_queries": len(data.tuning_ids),
            "num_evaluation_queries": len(
                data.evaluation_ids
            ),
            "evaluation_query_ids": [
                int(q) for q in data.evaluation_ids
            ],
            "num_configurations": sum(
                len(filters)
                for filters in frozen[
                    "configurations"
                ].values()
            ),
            "target_recall": frozen["target_recall"],
            "k": data.k,
        },

        "benchmark": {
            **data.config["benchmark"],
            "total_runtime_seconds": total_runtime,
            "latency_scope": "mask_based_search",
            "configuration_order": (
                "strategy_then_filter_sorted"
            ),
            "index_construction_included": False,
            "predicate_evaluation_included": False,
            "planner_overhead_included": False,
        },

        "acorn_graph_parameters": frozen[
            "acorn_graph_parameters"
        ],

        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "faiss": getattr(
                faiss,
                "__version__",
                "unknown",
            ),
        },

        "provenance": {
            "frozen_parameters_sha256": file_sha256(
                frozen_path
            ),
            "experiment_config_sha256": file_sha256(
                config_path
            ),
            "inputs": input_hashes,
        },

        "outputs": {
            name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": file_sha256(path),
            }
            for name, path in output_paths.items()
        },
    }

    temporary_path = manifest_path.with_suffix(
        ".json.tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
        )

    temporary_path.replace(manifest_path)


def collect_input_hashes(data):
    """Record the processed data and native executable used."""

    processed_dir = ROOT / "data" / "processed"

    filenames = [
        "vectors.npy",
        "queries.npy",
        "metadata_correlated.npy",
        "metadata_uncorrelated.npy",
        "filter_masks.npz",
        "ground_truth_ids.npz",
        "query_features.csv",
        "query_split.npz",
    ]

    paths = [
        processed_dir / name
        for name in filenames
    ]

    executable = Path(
        data.config["strategy_parameters"][
            "acorn"
        ]["executable"]
    )

    if not executable.is_absolute():
        executable = ROOT / executable

    paths.append(executable)

    return {
        str(path): file_sha256(path)
        for path in paths
    }


def main():

    parser = argparse.ArgumentParser(
        description="Run frozen held-out experiments"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs without executing searches",
    )

    args = parser.parse_args()

    config_path = (
        ROOT / "configs" / "experiment.yaml"
    )

    frozen_path = (
        ROOT / "configs" / "tuned_parameters.yaml"
    )

    data = load_benchmark_data(
        config_path=config_path,
    )

    frozen = load_frozen_parameters(frozen_path)

    raw_dir = (
        ROOT / data.config["output"]["raw_results"]
    )

    summary_dir = (
        ROOT / data.config["output"]["summaries"]
    )

    verify_provenance(
        frozen,
        config_path,
        raw_dir,
        summary_dir,
    )

    plan = build_evaluation_plan(
        data,
        frozen,
    )

    frozen_hash_before = file_sha256(frozen_path)
    config_hash_before = file_sha256(config_path)

    input_hashes = collect_input_hashes(data)

    print("Experimental artifacts loaded successfully.")
    print("Frozen parameters validated successfully.")
    print("Tuning provenance verified successfully.")

    print_evaluation_plan(data, plan)

    if args.dry_run:
        print(
            "\nDry run complete. No searches executed."
        )
        return

    output_paths = {
        "raw_results": (
            raw_dir / "experiment_results.csv"
        ),
        "query_summary": (
            summary_dir / "query_level_summary.csv"
        ),
        "configuration_summary": (
            summary_dir / "experiment_summary.csv"
        ),
        "workload_reference": (
            summary_dir / "workload_selection_reference.csv"
        ),
    }

    manifest_path = (
        summary_dir / "experiment_manifest.json"
    )

    # Protect existing held-out evidence.
    for path in [
        *output_paths.values(),
        manifest_path,
    ]:

        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing result: {path}"
            )

    results, runtime_summary, total_runtime = (
        execute_evaluation_plan(data, plan)
    )

    query_summary, configuration_summary = (
        summarize_evaluation(
            data,
            plan,
            results,
            runtime_summary,
        )
    )

    workload_reference = build_workload_reference(
        configuration_summary,
        target_recall=data.config["search"][
            "target_recall"
        ],
    )

    if len(workload_reference) != len(data.masks):
        raise RuntimeError(
            "Incomplete workload reference"
        )

    if file_sha256(frozen_path) != frozen_hash_before:
        raise RuntimeError(
            "Frozen parameters changed during evaluation"
        )

    if file_sha256(config_path) != config_hash_before:
        raise RuntimeError(
            "Experiment configuration changed"
        )

    if collect_input_hashes(data) != input_hashes:
        raise RuntimeError(
            "Experimental inputs changed during evaluation"
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_paths["raw_results"],
        index=False,
    )

    query_summary.to_csv(
        output_paths["query_summary"],
        index=False,
    )

    configuration_summary.to_csv(
        output_paths["configuration_summary"],
        index=False,
    )

    workload_reference.to_csv(
        output_paths["workload_reference"],
        index=False,
    )

    write_experiment_manifest(
        data=data,
        frozen=frozen,
        frozen_path=frozen_path,
        config_path=config_path,
        output_paths=output_paths,
        total_runtime=total_runtime,
        manifest_path=manifest_path,
        input_hashes=input_hashes,
    )

    display_columns = [
        "strategy",
        "filter_id",
        "mean_recall",
        "mean_latency_ms",
        "p95_latency_ms",
        "failure_rate",
        "meets_target_recall",
    ]

    print("\nFinal held-out results:")

    print(
        configuration_summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nFastest qualifying strategy per workload:")

    print(
        workload_reference[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nEvaluation validation checks:")

    print(
        f"Configurations: "
        f"{len(configuration_summary)}"
    )

    print(
        f"Measured searches: {len(results)}"
    )

    print(
        f"Query-level records: {len(query_summary)}"
    )

    print(
        f"Evaluation queries searched: "
        f"{results['query_id'].nunique()}"
    )

    print("Tuning queries searched: 0")
    print("Complete measurement coverage: True")
    print("Frozen parameters unchanged: True")
    print("Experimental inputs unchanged: True")

    print(
        "Configurations meeting recall target: "
        f"{int(configuration_summary['meets_target_recall'].sum())}"
        f"/{len(configuration_summary)}"
    )

    print("\nConfiguration runtime by strategy (seconds):")

    print(
        runtime_summary.groupby("strategy")[
            "configuration_runtime_seconds"
        ].agg(["count", "mean", "sum"])
        .round(2)
        .to_string()
    )

    print("\nHeld-out evaluation complete.")

    for path in output_paths.values():
        print(f"Saved: {path}")

    print(f"Saved: {manifest_path}")


if __name__ == "__main__":
    main()
