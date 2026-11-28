
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.metrics import (
    recall_at_k,
    is_failure,
)

from src.strategies.acorn import ACORNStrategy

from tests.validate_strategies import (
    load_npz,
    validate_result,
    summarize_results,
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    # --------------------------------------------------
    # 1. Load experiment configuration
    # --------------------------------------------------

    config_path = ROOT / "configs" / "experiment.yaml"

    with config_path.open("r") as file:
        config = yaml.safe_load(file)

    dataset_config = config["dataset"]
    search_config = config["search"]
    benchmark_config = config["benchmark"]
    acorn_config = config["strategy_parameters"]["acorn"]

    k = search_config["k"]
    num_warmup = benchmark_config["warmup_queries"]

    # One repetition for preliminary validation,
    # matching the baseline validation protocol.
    repetitions = 1

    if benchmark_config["num_threads"] != 1:
        raise ValueError(
            "ACORN validation requires single-threaded execution"
        )

    # --------------------------------------------------
    # 2. Load prepared experimental artifacts
    # --------------------------------------------------

    processed_dir = ROOT / "data" / "processed"

    vectors = np.load(
        processed_dir / "vectors.npy",
        allow_pickle=False,
    )

    queries = np.load(
        processed_dir / "queries.npy",
        allow_pickle=False,
    )

    metadata = {
        "uncorrelated": np.load(
            processed_dir / "metadata_uncorrelated.npy",
            allow_pickle=False,
        ),
        "correlated": np.load(
            processed_dir / "metadata_correlated.npy",
            allow_pickle=False,
        ),
    }

    masks = load_npz(
        processed_dir / "filter_masks.npz"
    )

    ground_truth_ids = load_npz(
        processed_dir / "ground_truth_ids.npz"
    )

    query_split = load_npz(
        processed_dir / "query_split.npz"
    )

    tuning_ids = query_split["tuning"]
    evaluation_ids = query_split["evaluation"]

    query_features = pd.read_csv(
        processed_dir / "query_features.csv"
    )

    query_features = query_features.set_index(
        ["query_id", "filter_id"]
    )

    if not query_features.index.is_unique:
        raise ValueError(
            "Duplicate query feature records"
        )

    # --------------------------------------------------
    # 3. Validate experimental artifacts
    # --------------------------------------------------

    expected_vector_shape = (
        dataset_config["num_vectors"],
        dataset_config["dimension"],
    )

    expected_query_shape = (
        dataset_config["num_queries"],
        dataset_config["dimension"],
    )

    if vectors.shape != expected_vector_shape:
        raise ValueError("Unexpected database shape")

    if queries.shape != expected_query_shape:
        raise ValueError("Unexpected query shape")

    if vectors.dtype != np.float32:
        raise ValueError("Vectors must be float32")

    if queries.dtype != np.float32:
        raise ValueError("Queries must be float32")

    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite database vectors")

    combined_ids = np.concatenate(
        [tuning_ids, evaluation_ids]
    )

    if not np.issubdtype(
        combined_ids.dtype,
        np.integer,
    ):
        raise ValueError("Query IDs must be integers")

    np.testing.assert_array_equal(
        np.sort(combined_ids),
        np.arange(len(queries)),
        err_msg="Invalid query partition",
    )

    expected_num_tuning = int(
        len(queries)
        * config["evaluation"]["tuning_fraction"]
    )

    if len(tuning_ids) != expected_num_tuning:
        raise ValueError(
            "Unexpected number of tuning queries"
        )

    if not np.isfinite(queries[tuning_ids]).all():
        raise ValueError("Nonfinite tuning queries")

    if num_warmup > len(tuning_ids):
        raise ValueError(
            "Not enough distinct tuning queries for warmup"
        )

    expected_filter_ids = {
        f"{prefix}_{round(selectivity * 100):03d}"
        for prefix in ["uncorr", "corr"]
        for selectivity in config["filters"]["selectivities"]
    }

    if set(masks) != expected_filter_ids:
        raise ValueError("Unexpected filter IDs")

    if set(ground_truth_ids) != set(masks):
        raise ValueError(
            "Ground truth and filter IDs do not match"
        )

    for correlation_type, values in metadata.items():

        if values.shape != (len(vectors),):
            raise ValueError(
                f"Invalid metadata shape: {correlation_type}"
            )

        if not np.issubdtype(
            values.dtype,
            np.integer,
        ):
            raise ValueError(
                "Metadata must contain integers"
            )

        np.testing.assert_array_equal(
            np.sort(values),
            np.arange(len(vectors)),
            err_msg="Metadata is not a rank permutation",
        )

    # Explicitly associate each filter with the
    # correct metadata realization.
    filter_metadata = {}

    for filter_id, mask in masks.items():

        if mask.shape != (len(vectors),):
            raise ValueError(
                f"Invalid mask shape: {filter_id}"
            )

        if mask.dtype != np.bool_:
            raise ValueError(
                f"Non-Boolean mask: {filter_id}"
            )

        if mask.sum() < k:
            raise ValueError(
                f"Insufficient eligible vectors: {filter_id}"
            )

        if filter_id.startswith("uncorr_"):
            correlation_type = "uncorrelated"
        elif filter_id.startswith("corr_"):
            correlation_type = "correlated"
        else:
            raise ValueError(
                f"Unknown filter: {filter_id}"
            )

        filter_metadata[filter_id] = correlation_type

        selectivity = int(
            filter_id.split("_")[1]
        ) / 100

        expected_mask = (
            metadata[correlation_type]
            < int(selectivity * len(vectors))
        )

        np.testing.assert_array_equal(
            mask,
            expected_mask,
            err_msg=(
                f"Filter and metadata mismatch: {filter_id}"
            ),
        )

        if ground_truth_ids[filter_id].shape != (
            len(queries),
            k,
        ):
            raise ValueError(
                f"Invalid ground truth shape: {filter_id}"
            )

    print("Experimental artifacts loaded successfully.")
    print(f"Database vectors: {vectors.shape}")
    print(f"Queries: {queries.shape}")
    print(f"Tuning queries: {len(tuning_ids)}")
    print(f"Held-out queries: {len(evaluation_ids)}")
    print(f"Filters: {len(masks)}")
    print(f"Requested neighbors: {k}")

    # --------------------------------------------------
    # 4. Initialize ACORN adapters
    # --------------------------------------------------

    strategies = {}

    for correlation_type, values in metadata.items():

        strategy = ACORNStrategy(
            metadata=values,
            **acorn_config,
        )

        strategy.build(vectors)

        strategies[correlation_type] = strategy

    print("\nACORN adapters initialized.")

    print(
        f"M={acorn_config['M']}, "
        f"gamma={acorn_config['gamma']}, "
        f"M_beta={acorn_config['M_beta']}, "
        f"ef_search={acorn_config['ef_search']}"
    )

    # --------------------------------------------------
    # 5. Execute one native batch per filter
    # --------------------------------------------------

    rows = []

    batch_queries = np.ascontiguousarray(
        queries[tuning_ids],
        dtype=np.float32,
    )

    for filter_id, mask in masks.items():

        correlation_type = filter_metadata[filter_id]

        strategy = strategies[correlation_type]

        print(
            f"\nValidating ACORN: {filter_id}",
            flush=True,
        )

        global_selectivity = float(mask.mean())

        # One filter-mask row per query.
        batch_masks = np.repeat(
            mask[None, :],
            repeats=len(tuning_ids),
            axis=0,
        )

        try:
            batch_results = strategy.search_batch(
                queries=batch_queries,
                filter_masks=batch_masks,
                k=k,
                warmup_queries=num_warmup,
                repetitions=repetitions,
            )

        except Exception as exc:
            raise RuntimeError(
                f"ACORN batch failed: {filter_id}"
            ) from exc

        if len(batch_results) != (
            len(tuning_ids) * repetitions
        ):
            raise RuntimeError(
                f"Unexpected batch size: {filter_id}"
            )

        # ----------------------------------------------
        # 6. Validate results and calculate metrics
        # ----------------------------------------------

        for item in batch_results:

            query_id = int(
                tuning_ids[item.case_id]
            )

            query = queries[query_id]

            result = item.result
            latency_ms = item.latency_ms

            expected_ids = ground_truth_ids[
                filter_id
            ][query_id]

            features = query_features.loc[
                (query_id, filter_id)
            ]

            if (
                features["correlation_type"]
                != correlation_type
            ):
                raise ValueError(
                    "Inconsistent correlation type"
                )

            if not np.isclose(
                float(features["global_selectivity"]),
                global_selectivity,
            ):
                raise ValueError(
                    "Inconsistent global selectivity"
                )

            try:
                validate_result(
                    result=result,
                    vectors=vectors,
                    query=query,
                    filter_mask=mask,
                    k=k,
                )

            except (ValueError, AssertionError) as exc:
                raise RuntimeError(
                    "Invalid ACORN result: "
                    f"filter={filter_id}, "
                    f"query={query_id}"
                ) from exc

            if (
                not np.isfinite(latency_ms)
                or latency_ms <= 0
            ):
                raise ValueError(
                    "Invalid native search latency"
                )

            recall = recall_at_k(
                retrieved_ids=result.ids,
                ground_truth_ids=expected_ids,
                k=k,
            )

            failure = is_failure(
                retrieved_ids=result.ids,
                k=k,
            )

            rows.append({
                "query_id": query_id,
                "filter_id": filter_id,
                "strategy": "acorn",
                "correlation_type": correlation_type,
                "global_selectivity": global_selectivity,
                "local_selectivity_exact": float(
                    features["local_selectivity_exact"]
                ),
                "k": k,
                "recall_at_k": recall,
                "latency_ms": latency_ms,
                "num_results": len(result.ids),
                "failure": failure,
                "candidate_count": None,
                "ef_search": strategy.ef_search,
                "M": strategy.M,
                "gamma": strategy.gamma,
                "M_beta": strategy.M_beta,
                "ef_construction": (
                    strategy.M * strategy.gamma
                ),
            })

        print(
            f"  {len(batch_results)} queries validated",
            flush=True,
        )

    # --------------------------------------------------
    # 7. Verify complete experimental coverage
    # --------------------------------------------------

    results = pd.DataFrame(rows)

    expected_rows = (
        len(tuning_ids)
        * len(masks)
        * repetitions
    )

    if len(results) != expected_rows:
        raise RuntimeError(
            "Unexpected number of result rows"
        )

    if results.duplicated(
        ["query_id", "filter_id", "strategy"]
    ).any():
        raise RuntimeError(
            "Duplicate experimental records"
        )

    expected_cases = {
        (int(query_id), filter_id)
        for query_id in tuning_ids
        for filter_id in masks
    }

    actual_cases = set(
        zip(
            results["query_id"],
            results["filter_id"],
        )
    )

    if actual_cases != expected_cases:
        raise RuntimeError(
            "Missing or unexpected experimental cases"
        )

    held_out_searched = len(
        set(results["query_id"])
        & set(evaluation_ids)
    )

    if held_out_searched != 0:
        raise RuntimeError(
            "Held-out query leakage detected"
        )

    # --------------------------------------------------
    # 8. Save raw validation results
    # --------------------------------------------------

    raw_dir = ROOT / config["output"]["raw_results"]

    raw_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path = raw_dir / "acorn_validation.csv"

    results.to_csv(
        raw_path,
        index=False,
    )

    # --------------------------------------------------
    # 9. Generate configuration-level summary
    # --------------------------------------------------

    summary = summarize_results(results)

    summary["M"] = acorn_config["M"]
    summary["gamma"] = acorn_config["gamma"]
    summary["M_beta"] = acorn_config["M_beta"]
    summary["ef_search"] = acorn_config["ef_search"]

    summary["meets_target_recall"] = (
        summary["mean_recall"]
        >= search_config["target_recall"]
    )

    summary_dir = (
        ROOT / config["output"]["summaries"] / "validation"
    )

    summary_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        summary_dir / "acorn_validation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------
    # 10. Print validation results
    # --------------------------------------------------

    display_columns = [
        "strategy",
        "filter_id",
        "num_queries",
        "mean_recall",
        "min_recall",
        "mean_latency_ms",
        "p95_latency_ms",
        "failure_rate",
        "mean_num_results",
        "meets_target_recall",
    ]

    print("\nACORN validation summary:")

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nValidation checks:")
    print(f"Measured searches: {len(results)}")
    print(f"Configurations: {len(summary)}")
    print("All returned IDs valid: True")
    print("All returned IDs unique: True")
    print("All returned vectors eligible: True")
    print("All returned distances valid: True")

    print(
        f"Held-out queries searched: "
        f"{held_out_searched}"
    )

    print(
        "Configurations meeting target recall: "
        f"{summary['meets_target_recall'].sum()}"
        f"/{len(summary)}"
    )

    print(f"\nRaw results saved to: {raw_path}")
    print(f"Summary saved to: {summary_path}")

    print("\nACORN dataset validation complete.")


if __name__ == "__main__":
    main()
