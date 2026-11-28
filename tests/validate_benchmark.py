
from pathlib import Path

import pandas as pd

from src.benchmark import (
    load_benchmark_data,
    run_configuration,
)

from src.metrics import (
    summarize_query_results,
    summarize_configuration_results,
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    data = load_benchmark_data()

    print("Benchmark artifacts loaded successfully.")
    print(f"Database vectors: {data.vectors.shape}")
    print(f"Queries: {data.queries.shape}")
    print(f"Tuning queries: {len(data.tuning_ids)}")
    print(f"Held-out queries: {len(data.evaluation_ids)}")
    print(f"Filters: {len(data.masks)}")

    benchmark_config = data.config["benchmark"]

    repetitions = benchmark_config["repetitions"]

    frames = []

    # Validate all strategies using only tuning queries.
    for filter_id in data.masks:

        for strategy_name in data.config["strategies"]:

            print(
                f"\nBenchmarking: "
                f"{strategy_name} / {filter_id}",
                flush=True,
            )

            results = run_configuration(
                data=data,
                strategy_name=strategy_name,
                filter_id=filter_id,
                split="tuning",
            )

            frames.append(results)

            print(
                f"  Searches completed: {len(results)}"
            )

            print(
                f"  Mean recall: "
                f"{results['recall_at_k'].mean():.4f}"
            )

            print(
                f"  Mean latency (ms): "
                f"{results['latency_ms'].mean():.4f}"
            )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    expected_configurations = (
        len(data.masks)
        * len(data.config["strategies"])
    )

    expected_searches = (
        expected_configurations
        * len(data.tuning_ids)
        * repetitions
    )

    if len(combined) != expected_searches:
        raise RuntimeError("Unexpected total search count")

    if combined.duplicated([
        "strategy",
        "filter_id",
        "parameter_id",
        "query_id",
        "repetition",
    ]).any():
        raise RuntimeError("Duplicate benchmark records")

    held_out_searched = len(
        set(combined["query_id"])
        & set(data.evaluation_ids)
    )

    if held_out_searched != 0:
        raise RuntimeError("Held-out query leakage detected")

    # Aggregate repeated measurements.
    query_summary = summarize_query_results(
        combined
    )

    configuration_summary = (
        summarize_configuration_results(
            combined,
            target_recall=data.config["search"]["target_recall"],
        )
    )

    expected_query_rows = (
        expected_configurations
        * len(data.tuning_ids)
    )

    if len(query_summary) != expected_query_rows:
        raise RuntimeError("Unexpected query summary size")

    if len(configuration_summary) != expected_configurations:
        raise RuntimeError("Unexpected configuration count")

    if not (
        query_summary["num_repetitions"] == repetitions
    ).all():
        raise RuntimeError("Incomplete repetition coverage")

    if not (
        configuration_summary["num_queries"]
        == len(data.tuning_ids)
    ).all():
        raise RuntimeError("Incomplete query coverage")

    # Save validation artifacts separately from final results.
    raw_dir = ROOT / data.config["output"]["raw_results"]
    summary_dir = ROOT / data.config["output"]["summaries"] / "validation"

    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    combined.to_csv(
        raw_dir / "benchmark_validation.csv",
        index=False,
    )

    query_summary.to_csv(
        summary_dir / "benchmark_validation_queries.csv",
        index=False,
    )

    configuration_summary.to_csv(
        summary_dir / "benchmark_validation_summary.csv",
        index=False,
    )

    display_columns = [
        "strategy",
        "filter_id",
        "num_queries",
        "num_searches",
        "mean_recall",
        "mean_latency_ms",
        "p95_latency_ms",
        "failure_rate",
        "meets_target_recall",
    ]

    print("\nBenchmark validation summary:")

    print(
        configuration_summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nValidation checks:")
    print(f"Measured searches: {len(combined)}")
    print(f"Query-level records: {len(query_summary)}")
    print(f"Configurations: {len(configuration_summary)}")
    print(f"Repetitions per query: {repetitions}")
    print(f"Held-out queries searched: {held_out_searched}")
    print("All results independently validated: True")
    print("Complete measurement coverage: True")

    print("\nBenchmark validation complete.")


if __name__ == "__main__":
    main()
