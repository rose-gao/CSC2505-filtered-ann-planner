
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import yaml

from threadpoolctl import threadpool_limits

from src.metrics import (
    recall_at_k,
    is_failure,
    timed_search,
)

from src.strategies.base import SearchResult
from src.strategies.prefilter import PrefilterStrategy
from src.strategies.postfilter import PostfilterStrategy
from src.strategies.acorn import ACORNStrategy

from scripts.validate_strategies import (
    load_npz,
    validate_result,
)


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class BenchmarkData:
    """Prepared artifacts shared by all benchmark runs."""

    config: dict
    vectors: np.ndarray
    queries: np.ndarray
    metadata: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    ground_truth_ids: dict[str, np.ndarray]
    query_features: pd.DataFrame
    tuning_ids: np.ndarray
    evaluation_ids: np.ndarray

    @property
    def k(self) -> int:
        return self.config["search"]["k"]

    def get_query_ids(
        self,
        split: str,
    ) -> np.ndarray:
        """Return query IDs belonging to the requested split."""

        if split == "tuning":
            return self.tuning_ids.copy()

        if split == "evaluation":
            return self.evaluation_ids.copy()

        raise ValueError(f"Unknown query split: {split}")



# =====================================================
# Load experimental artifacts
# =====================================================

def load_benchmark_data(
    config_path: Path | None = None,
    processed_dir: Path | None = None,
) -> BenchmarkData:
    """Load and validate prepared benchmark artifacts."""

    if config_path is None:
        config_path = ROOT / "configs" / "experiment.yaml"

    if processed_dir is None:
        processed_dir = ROOT / "data" / "processed"

    with Path(config_path).open("r") as file:
        config = yaml.safe_load(file)

    processed_dir = Path(processed_dir)

    vectors = np.load(
        processed_dir / "vectors.npy",
        allow_pickle=False,
    )

    queries = np.load(
        processed_dir / "queries.npy",
        allow_pickle=False,
    )

    metadata = {
        correlation_type: np.load(
            processed_dir / f"metadata_{correlation_type}.npy",
            allow_pickle=False,
        )
        for correlation_type in config["filters"]["correlation_types"]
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

    query_features = pd.read_csv(
        processed_dir / "query_features.csv"
    ).set_index(
        ["query_id", "filter_id"],
        verify_integrity=True,
    )

    data = BenchmarkData(
        config=config,
        vectors=vectors,
        queries=queries,
        metadata=metadata,
        masks=masks,
        ground_truth_ids=ground_truth_ids,
        query_features=query_features,
        tuning_ids=query_split["tuning"],
        evaluation_ids=query_split["evaluation"],
    )

    validate_benchmark_data(data)

    return data


def get_correlation_type(filter_id: str) -> str:
    """Identify the metadata realization for a filter."""

    if filter_id.startswith("uncorr_"):
        return "uncorrelated"

    if filter_id.startswith("corr_"):
        return "correlated"

    raise ValueError(f"Unknown filter ID: {filter_id}")


def validate_benchmark_data(
    data: BenchmarkData,
) -> None:
    """Check consistency of all experimental artifacts."""

    dataset_config = data.config["dataset"]

    N = dataset_config["num_vectors"]
    d = dataset_config["dimension"]
    Q = dataset_config["num_queries"]

    k = data.k

    if data.vectors.shape != (N, d):
        raise ValueError("Unexpected database shape")

    if data.queries.shape != (Q, d):
        raise ValueError("Unexpected query shape")

    for name, values in [
        ("vectors", data.vectors),
        ("queries", data.queries),
    ]:
        if values.dtype != np.float32:
            raise ValueError(f"{name} must be float32")

        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {name}")

    if not 1 <= k <= N:
        raise ValueError("Invalid requested neighbor count")

    if data.config["benchmark"]["num_threads"] != 1:
        raise ValueError(
            "Benchmark requires single-threaded execution"
        )

    # Verify the saved query partition.
    for ids in [data.tuning_ids, data.evaluation_ids]:

        if ids.ndim != 1:
            raise ValueError("Query split must be 1D")

        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Query IDs must be integers")

        if len(ids) == 0:
            raise ValueError("Empty query split")

    combined_ids = np.concatenate([
        data.tuning_ids,
        data.evaluation_ids,
    ])

    np.testing.assert_array_equal(
        np.sort(combined_ids),
        np.arange(Q),
        err_msg="Invalid query partition",
    )

    expected_tuning = int(
        Q * data.config["evaluation"]["tuning_fraction"]
    )

    if len(data.tuning_ids) != expected_tuning:
        raise ValueError("Unexpected tuning split size")

    # Verify metadata rank permutations.
    for name, values in data.metadata.items():

        if values.shape != (N,):
            raise ValueError(f"Invalid metadata shape: {name}")

        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Metadata must contain integers")

        np.testing.assert_array_equal(
            np.sort(values),
            np.arange(N),
            err_msg=f"Invalid metadata permutation: {name}",
        )

    # Verify filter coverage.
    expected_filters = {
        f"{prefix}_{round(s * 100):03d}"
        for prefix in ["uncorr", "corr"]
        for s in data.config["filters"]["selectivities"]
    }

    if set(data.masks) != expected_filters:
        raise ValueError("Unexpected filter IDs")

    if set(data.ground_truth_ids) != expected_filters:
        raise ValueError("Ground truth/filter mismatch")

    expected_feature_keys = {
        (query_id, filter_id)
        for query_id in range(Q)
        for filter_id in expected_filters
    }

    if not data.query_features.index.is_unique:
        raise ValueError("Duplicate query feature records")

    if set(data.query_features.index) != expected_feature_keys:
        raise ValueError("Incomplete query feature coverage")

    for filter_id, mask in data.masks.items():

        correlation_type = get_correlation_type(filter_id)

        if mask.shape != (N,):
            raise ValueError(f"Invalid mask: {filter_id}")

        if mask.dtype != np.bool_:
            raise ValueError("Filter masks must be Boolean")

        if mask.sum() < k:
            raise ValueError("Insufficient eligible vectors")

        selectivity = int(filter_id.split("_")[1]) / 100

        expected_mask = (
            data.metadata[correlation_type]
            < int(selectivity * N)
        )

        np.testing.assert_array_equal(
            mask,
            expected_mask,
            err_msg=f"Metadata/filter mismatch: {filter_id}",
        )

        # Verify ground truth structure and eligibility.
        expected_ids = data.ground_truth_ids[filter_id]

        if expected_ids.shape != (Q, k):
            raise ValueError("Invalid ground truth shape")

        if not np.issubdtype(expected_ids.dtype, np.integer):
            raise ValueError("Ground truth IDs must be integers")

        if np.any(expected_ids < 0) or np.any(expected_ids >= N):
            raise ValueError("Invalid ground truth IDs")

        if not np.all(mask[expected_ids]):
            raise ValueError("Ineligible ground truth IDs")

        if any(
            len(np.unique(row)) != k
            for row in expected_ids
        ):
            raise ValueError("Duplicate ground truth IDs")

        # Verify query feature consistency.
        features = data.query_features.xs(
            filter_id,
            level="filter_id",
        )

        if not (
            features["correlation_type"] == correlation_type
        ).all():
            raise ValueError("Inconsistent correlation type")

        if not np.allclose(
            features["global_selectivity"],
            mask.mean(),
        ):
            raise ValueError("Inconsistent global selectivity")

        local = features["local_selectivity_exact"].to_numpy()

        if (
            not np.isfinite(local).all()
            or np.any(local < 0)
            or np.any(local > 1)
        ):
            raise ValueError("Invalid local selectivity")


# =====================================================
# Strategy initialization
# =====================================================

def resolve_parameters(
    data: BenchmarkData,
    strategy_name: str,
    overrides: dict | None = None,
) -> dict:
    """Combine default parameters with explicit overrides."""

    if strategy_name not in data.config["strategies"]:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    parameters = dict(
        data.config["strategy_parameters"][strategy_name]
    )

    if overrides is not None:

        unknown = set(overrides) - set(parameters)

        if unknown:
            raise ValueError(
                f"Unknown parameters: {sorted(unknown)}"
            )

        parameters.update(overrides)

    return parameters


def make_parameter_id(
    strategy_name: str,
    parameters: dict,
) -> str:
    """Generate a stable identifier for algorithm parameters."""

    if strategy_name == "prefilter":
        return "prefilter_exact"

    if strategy_name == "postfilter":
        return (
            f"post_m{parameters['M']}"
            f"_efc{parameters['ef_construction']}"
            f"_ef{parameters['ef_search']}"
            f"_c{parameters['candidate_count']}"
        )

    if strategy_name == "acorn":
        return (
            f"acorn_m{parameters['M']}"
            f"_g{parameters['gamma']}"
            f"_b{parameters['M_beta']}"
            f"_ef{parameters['ef_search']}"
        )

    raise ValueError(f"Unknown strategy: {strategy_name}")


def create_strategy(
    data: BenchmarkData,
    strategy_name: str,
    filter_id: str,
    parameters: dict,
):
    """Initialize and prepare one search strategy."""

    if filter_id not in data.masks:
        raise ValueError(f"Unknown filter: {filter_id}")

    if strategy_name == "prefilter":

        if parameters["backend"] != "numpy":
            raise ValueError("Unsupported prefilter backend")

        strategy = PrefilterStrategy()

    elif strategy_name == "postfilter":

        strategy = PostfilterStrategy(**parameters)

    elif strategy_name == "acorn":

        correlation_type = get_correlation_type(filter_id)

        strategy = ACORNStrategy(
            metadata=data.metadata[correlation_type],
            **parameters,
        )

    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    strategy.build(data.vectors)

    return strategy


# =====================================================
# Execute measured searches
# =====================================================

@dataclass
class SearchMeasurement:
    """One measured query execution."""

    query_id: int
    repetition: int
    result: SearchResult
    latency_ms: float


def execute_searches(
    strategy,
    strategy_name: str,
    queries: np.ndarray,
    query_ids: np.ndarray,
    filter_mask: np.ndarray,
    k: int,
    warmup_queries: int,
    repetitions: int,
):
    """Yield measured searches using the appropriate backend."""

    if strategy_name == "acorn":

        batch_queries = np.ascontiguousarray(
            queries[query_ids],
            dtype=np.float32,
        )

        batch_masks = np.repeat(
            filter_mask[None, :],
            repeats=len(query_ids),
            axis=0,
        )

        batch_results = strategy.search_batch(
            queries=batch_queries,
            filter_masks=batch_masks,
            k=k,
            warmup_queries=warmup_queries,
            repetitions=repetitions,
        )

        for item in batch_results:

            if not 0 <= item.case_id < len(query_ids):
                raise ValueError("Invalid native case ID")

            yield SearchMeasurement(
                query_id=int(query_ids[item.case_id]),
                repetition=item.repetition,
                result=item.result,
                latency_ms=item.latency_ms,
            )

    else:

        # Untimed warmup searches.
        for query_id in query_ids[:warmup_queries]:

            strategy.search(
                queries[query_id],
                filter_mask,
                k=k,
            )

        # Repetition-major order, matching native ACORN.
        for repetition in range(repetitions):

            for query_id in query_ids:

                result, latency_ms = timed_search(
                    strategy=strategy,
                    query=queries[query_id],
                    filter_mask=filter_mask,
                    k=k,
                )

                yield SearchMeasurement(
                    query_id=int(query_id),
                    repetition=repetition,
                    result=result,
                    latency_ms=latency_ms,
                )


# =====================================================
# Record individual measurements
# =====================================================

def make_measurement_row(
    data: BenchmarkData,
    strategy_name: str,
    filter_id: str,
    split: str,
    parameter_id: str,
    parameters: dict,
    measurement: SearchMeasurement,
) -> dict:
    """Validate one result and calculate its metrics."""

    query_id = measurement.query_id
    result = measurement.result
    latency_ms = measurement.latency_ms

    mask = data.masks[filter_id]
    query = data.queries[query_id]

    expected_ids = data.ground_truth_ids[
        filter_id
    ][query_id]

    features = data.query_features.loc[
        (query_id, filter_id)
    ]

    try:
        validate_result(
            result=result,
            vectors=data.vectors,
            query=query,
            filter_mask=mask,
            k=data.k,
        )

    except (ValueError, AssertionError) as exc:
        raise RuntimeError(
            f"Invalid benchmark result: "
            f"strategy={strategy_name}, "
            f"filter={filter_id}, "
            f"query={query_id}, "
            f"repetition={measurement.repetition}"
        ) from exc

    if not np.isfinite(latency_ms) or latency_ms <= 0:
        raise ValueError("Invalid search latency")

    recall = recall_at_k(
        retrieved_ids=result.ids,
        ground_truth_ids=expected_ids,
        k=data.k,
    )

    failure = is_failure(
        retrieved_ids=result.ids,
        k=data.k,
    )

    if strategy_name == "prefilter":

        if failure or recall != 1.0:
            raise RuntimeError(
                f"Exact prefilter mismatch: "
                f"filter={filter_id}, query={query_id}"
            )

    ef_construction = parameters.get("ef_construction")

    if strategy_name == "acorn":
        ef_construction = (
            parameters["M"] * parameters["gamma"]
        )

    return {
        "split": split,
        "strategy": strategy_name,
        "filter_id": filter_id,
        "parameter_id": parameter_id,
        "query_id": query_id,
        "repetition": measurement.repetition,

        # Workload characteristics
        "correlation_type": get_correlation_type(filter_id),
        "global_selectivity": float(mask.mean()),
        "local_selectivity_exact": float(
            features["local_selectivity_exact"]
        ),
        "k": data.k,

        # Performance measurements
        "recall_at_k": recall,
        "latency_ms": latency_ms,
        "num_results": len(result.ids),
        "failure": failure,

        # Algorithm parameters
        "M": parameters.get("M"),
        "ef_construction": ef_construction,
        "ef_search": parameters.get("ef_search"),
        "candidate_count": parameters.get("candidate_count"),
        "gamma": parameters.get("gamma"),
        "M_beta": parameters.get("M_beta"),
    }


# =====================================================
# Public benchmark interface
# =====================================================

def validate_measurement_coverage(
    results: pd.DataFrame,
    query_ids: np.ndarray,
    repetitions: int,
) -> None:
    """Ensure every expected query/repetition was measured."""

    expected_pairs = {
        (int(query_id), repetition)
        for query_id in query_ids
        for repetition in range(repetitions)
    }

    if len(results) != len(expected_pairs):
        raise RuntimeError(
            "Unexpected number of benchmark measurements"
        )

    if results.duplicated(
        ["query_id", "repetition"]
    ).any():
        raise RuntimeError("Duplicate benchmark measurements")

    actual_pairs = set(zip(
        results["query_id"],
        results["repetition"],
    ))

    if actual_pairs != expected_pairs:
        raise RuntimeError(
            "Missing or unexpected query/repetition pairs"
        )


def run_configuration(
    data: BenchmarkData,
    strategy_name: str,
    filter_id: str,
    split: str,
    parameter_overrides: dict | None = None,
    warmup_queries: int | None = None,
    repetitions: int | None = None,
) -> pd.DataFrame:
    """
    Benchmark one strategy/filter/parameter configuration.

    Returns one row per measured query and repetition.
    Index construction and warmup are excluded from latency.
    """

    query_ids = data.get_query_ids(split)

    if filter_id not in data.masks:
        raise ValueError(f"Unknown filter: {filter_id}")

    benchmark_config = data.config["benchmark"]

    if warmup_queries is None:
        warmup_queries = benchmark_config["warmup_queries"]

    if repetitions is None:
        repetitions = benchmark_config["repetitions"]

    for name, value, minimum in [
        ("warmup_queries", warmup_queries, 0),
        ("repetitions", repetitions, 1),
    ]:

        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or value < minimum
        ):
            raise ValueError(f"Invalid {name}")

    if warmup_queries > len(query_ids):
        raise ValueError("Insufficient distinct warmup queries")

    parameters = resolve_parameters(
        data=data,
        strategy_name=strategy_name,
        overrides=parameter_overrides,
    )

    parameter_id = make_parameter_id(
        strategy_name,
        parameters,
    )

    mask = data.masks[filter_id]

    rows = []

    # Control supported numerical-library thread pools.
    with threadpool_limits(limits=1):

        previous_threads = faiss.omp_get_max_threads()

        faiss.omp_set_num_threads(1)

        try:

            strategy = create_strategy(
                data=data,
                strategy_name=strategy_name,
                filter_id=filter_id,
                parameters=parameters,
            )

            measurements = execute_searches(
                strategy=strategy,
                strategy_name=strategy_name,
                queries=data.queries,
                query_ids=query_ids,
                filter_mask=mask,
                k=data.k,
                warmup_queries=warmup_queries,
                repetitions=repetitions,
            )

            allowed_ids = set(query_ids)

            for measurement in measurements:

                if measurement.query_id not in allowed_ids:
                    raise RuntimeError(
                        "Unexpected query split membership"
                    )

                row = make_measurement_row(
                    data=data,
                    strategy_name=strategy_name,
                    filter_id=filter_id,
                    split=split,
                    parameter_id=parameter_id,
                    parameters=parameters,
                    measurement=measurement,
                )

                rows.append(row)

        finally:
            faiss.omp_set_num_threads(previous_threads)

    results = pd.DataFrame(rows)

    validate_measurement_coverage(
        results=results,
        query_ids=query_ids,
        repetitions=repetitions,
    )

    return results
