
from pathlib import Path

import pandas as pd

from tests.validate_strategies import (
    summarize_results,
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    raw_dir = ROOT / "results" / "raw"
    summary_dir = ROOT / "results" / "summaries" / "validation"

    baseline = pd.read_csv(
        raw_dir / "strategy_validation.csv"
    )

    acorn = pd.read_csv(
        raw_dir / "acorn_validation.csv"
    )

    expected_baselines = {
        "prefilter",
        "postfilter",
    }

    if set(baseline["strategy"]) != expected_baselines:
        raise ValueError(
            "Unexpected baseline strategies"
        )

    if set(acorn["strategy"]) != {"acorn"}:
        raise ValueError(
            "Unexpected ACORN strategy records"
        )

    # Verify that all strategies evaluated
    # exactly the same query/filter cases.
    acorn_cases = set(
        zip(
            acorn["query_id"],
            acorn["filter_id"],
        )
    )

    for name in expected_baselines:

        subset = baseline[
            baseline["strategy"] == name
        ]

        cases = set(
            zip(
                subset["query_id"],
                subset["filter_id"],
            )
        )

        if cases != acorn_cases:
            raise ValueError(
                f"Workload mismatch: {name}"
            )

    combined = pd.concat(
        [baseline, acorn],
        ignore_index=True,
    )

    if combined.duplicated(
        ["query_id", "filter_id", "strategy"]
    ).any():
        raise ValueError(
            "Duplicate validation records"
        )

    summary = summarize_results(combined)

    raw_path = (
        raw_dir / "combined_strategy_validation.csv"
    )

    summary_path = (
        summary_dir
        / "combined_strategy_validation_summary.csv"
    )

    combined.to_csv(
        raw_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        f"Combined validation searches: {len(combined)}"
    )

    print(
        f"Configurations: {len(summary)}"
    )

    for metric in [
        "mean_recall",
        "mean_latency_ms",
        "failure_rate",
    ]:

        comparison = summary.pivot(
            index="filter_id",
            columns="strategy",
            values=metric,
        )

        comparison = comparison[
            ["prefilter", "postfilter", "acorn"]
        ]

        print(f"\n{metric}:")

        print(
            comparison.round(4).to_string()
        )

    print(f"\nCombined raw results: {raw_path}")
    print(f"Combined summary: {summary_path}")


if __name__ == "__main__":
    main()
