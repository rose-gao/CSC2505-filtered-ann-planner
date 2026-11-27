
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import os
import subprocess

import numpy as np
import pandas as pd

from .base import SearchResult


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TimedSearchResult:
    """Result of one measured native ACORN search."""

    case_id: int
    repetition: int
    result: SearchResult
    latency_ms: float


class ACORNStrategy:
    """Batched filtered ANN search using native ACORN."""

    def __init__(
        self,
        metadata: np.ndarray,
        M: int = 32,
        gamma: int = 12,
        M_beta: int = 32,
        ef_search: int = 256,
        executable: str | Path = (
            "third_party/acorn/build/acorn_benchmark.exe"
        ),
        runtime_bin_dir: str | Path | None = (
            "C:/msys64/ucrt64/bin"
        ),
        timeout_seconds: int = 600,
    ) -> None:

        parameters = {
            "M": M,
            "gamma": gamma,
            "M_beta": M_beta,
            "ef_search": ef_search,
            "timeout_seconds": timeout_seconds,
        }

        for name, value in parameters.items():
            self._validate_integer(name, value, minimum=1)

        if M < 2:
            raise ValueError("M must be at least 2")

        if int(M) * int(gamma) > np.iinfo(np.int32).max // 2:
            raise ValueError("Graph parameter overflow")

        if M_beta > 2 * int(M) * int(gamma):
            raise ValueError(
                "M_beta must not exceed 2 * M * gamma"
            )

        metadata = np.asarray(metadata)

        if metadata.ndim != 1 or len(metadata) == 0:
            raise ValueError(
                "Metadata must be a nonempty 1D array"
            )

        if not np.issubdtype(metadata.dtype, np.integer):
            raise ValueError("Metadata must contain integers")

        limits = np.iinfo(np.int32)

        if (
            int(metadata.min()) < limits.min
            or int(metadata.max()) > limits.max
        ):
            raise ValueError("Metadata exceeds int32 range")

        self.metadata = np.array(
            metadata,
            dtype="<i4",
            order="C",
            copy=True,
        )

        self.M = int(M)
        self.gamma = int(gamma)
        self.M_beta = int(M_beta)
        self.ef_search = int(ef_search)
        self.timeout_seconds = int(timeout_seconds)

        self.executable = Path(executable)

        if not self.executable.is_absolute():
            self.executable = ROOT / self.executable

        self.runtime_bin_dir = (
            Path(runtime_bin_dir)
            if runtime_bin_dir is not None
            else None
        )

        self.vectors = None
        self.num_vectors = 0
        self.dimension = 0

    # --------------------------------------------------
    # Parameter validation
    # --------------------------------------------------

    @staticmethod
    def _validate_integer(
        name: str,
        value: int,
        minimum: int = 1,
    ) -> None:

        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or value < minimum
        ):
            raise ValueError(
                f"{name} must be an integer >= {minimum}"
            )

    # --------------------------------------------------
    # Prepare database
    # --------------------------------------------------

    def build(self, vectors: np.ndarray) -> None:
        """
        Prepare database vectors for native execution.

        The actual ACORN graph is constructed inside
        the executable when search_batch() is called.
        """

        vectors = np.asarray(vectors)

        if vectors.ndim != 2:
            raise ValueError("Vectors must be a 2D array")

        if vectors.shape[0] == 0 or vectors.shape[1] == 0:
            raise ValueError("Vectors must be nonempty")

        if len(vectors) != len(self.metadata):
            raise ValueError(
                "Metadata length must match database size"
            )

        vectors = np.array(
            vectors,
            dtype="<f4",
            order="C",
            copy=True,
        )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Vectors must contain finite values"
            )

        self.vectors = vectors
        self.num_vectors, self.dimension = vectors.shape

    # --------------------------------------------------
    # Update search parameters
    # --------------------------------------------------

    def set_search_parameters(
        self,
        ef_search: int,
    ) -> None:
        """
        Update ef_search for the next batch.

        The current executable reconstructs its index
        on each invocation.
        """

        self._validate_integer("ef_search", ef_search)
        self.ef_search = int(ef_search)

    # --------------------------------------------------
    # Prepare subprocess environment
    # --------------------------------------------------

    def _get_environment(self) -> dict[str, str]:

        env = os.environ.copy()

        env["OMP_NUM_THREADS"] = "1"
        env["OMP_DYNAMIC"] = "FALSE"
        env["OPENBLAS_NUM_THREADS"] = "1"

        if self.runtime_bin_dir is not None:

            if not self.runtime_bin_dir.is_dir():
                raise FileNotFoundError(
                    "ACORN runtime directory not found: "
                    f"{self.runtime_bin_dir}"
                )

            env["PATH"] = (
                str(self.runtime_bin_dir)
                + os.pathsep
                + env.get("PATH", "")
            )

        return env

    # --------------------------------------------------
    # Execute batched search
    # --------------------------------------------------

    def search_batch(
        self,
        queries: np.ndarray,
        filter_masks: np.ndarray,
        k: int = 10,
        warmup_queries: int = 10,
        repetitions: int = 5,
    ) -> list[TimedSearchResult]:
        """
        Execute one batch of query/filter cases.

        queries:      shape (Q, dimension)
        filter_masks: shape (Q, num_vectors)

        Each query row corresponds to one filter-mask row.

        Returns one TimedSearchResult per case and
        repetition, in repetition-major order.
        """

        if self.vectors is None:
            raise RuntimeError(
                "Strategy has not been built"
            )

        self._validate_integer("k", k)
        self._validate_integer(
            "warmup_queries",
            warmup_queries,
            minimum=0,
        )
        self._validate_integer(
            "repetitions",
            repetitions,
        )

        k = int(k)
        repetitions = int(repetitions)
        warmup_queries = int(warmup_queries)

        if k > self.num_vectors:
            raise ValueError("k exceeds database size")

        if self.ef_search < k:
            raise ValueError(
                "ef_search must be at least k"
            )

        queries = np.asarray(queries)
        filter_masks = np.asarray(filter_masks)

        if (
            queries.ndim != 2
            or queries.shape[1] != self.dimension
            or len(queries) == 0
        ):
            raise ValueError("Invalid query batch shape")

        Q = len(queries)

        if filter_masks.shape != (
            Q,
            self.num_vectors,
        ):
            raise ValueError(
                "Invalid filter mask batch shape"
            )

        if filter_masks.dtype != np.bool_:
            raise ValueError(
                "Filter masks must be Boolean"
            )

        queries = np.ascontiguousarray(
            queries,
            dtype="<f4",
        )

        if not np.isfinite(queries).all():
            raise ValueError(
                "Queries must contain finite values"
            )

        if not self.executable.is_file():
            raise FileNotFoundError(
                f"ACORN executable not found: "
                f"{self.executable}"
            )

        # Each invocation receives an isolated workspace.
        with TemporaryDirectory(
            prefix="acorn_batch_"
        ) as temporary_directory:

            work_dir = Path(temporary_directory)

            vectors_path = work_dir / "vectors.bin"
            metadata_path = work_dir / "metadata.bin"
            queries_path = work_dir / "queries.bin"
            masks_path = work_dir / "masks.bin"
            output_path = work_dir / "results.csv"

            self.vectors.tofile(vectors_path)
            self.metadata.tofile(metadata_path)
            queries.tofile(queries_path)

            np.ascontiguousarray(
                filter_masks,
                dtype=np.uint8,
            ).tofile(masks_path)

            command = [
                str(self.executable),
                str(vectors_path),
                str(metadata_path),
                str(queries_path),
                str(masks_path),
                str(output_path),
                str(self.num_vectors),
                str(self.dimension),
                str(Q),
                str(k),
                str(self.M),
                str(self.gamma),
                str(self.M_beta),
                str(self.ef_search),
                str(warmup_queries),
                str(repetitions),
            ]

            try:
                completed = subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    env=self._get_environment(),
                    timeout=self.timeout_seconds,
                )

            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    "ACORN executable failed.\n"
                    f"Exit code: {exc.returncode}\n"
                    f"STDOUT:\n{exc.stdout}\n"
                    f"STDERR:\n{exc.stderr}"
                ) from exc

            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    "ACORN execution timed out after "
                    f"{self.timeout_seconds} seconds"
                ) from exc

            if not output_path.is_file():
                raise RuntimeError(
                    "ACORN did not produce an output CSV.\n"
                    f"{completed.stdout}\n"
                    f"{completed.stderr}"
                )

            return self._parse_results(
                output_path=output_path,
                filter_masks=filter_masks,
                k=k,
                repetitions=repetitions,
            )

    # --------------------------------------------------
    # Parse and validate native results
    # --------------------------------------------------

    def _parse_results(
        self,
        output_path: Path,
        filter_masks: np.ndarray,
        k: int,
        repetitions: int,
    ) -> list[TimedSearchResult]:

        Q = len(filter_masks)

        id_columns = [
            f"id_{i}" for i in range(k)
        ]

        distance_columns = [
            f"distance_{i}" for i in range(k)
        ]

        expected_columns = [
            "case_id",
            "repetition",
            "latency_ms",
            "num_results",
            *id_columns,
            *distance_columns,
        ]

        integer_columns = [
            "case_id",
            "repetition",
            "num_results",
            *id_columns,
        ]

        frame = pd.read_csv(
            output_path,
            dtype={
                name: np.int64
                for name in integer_columns
            },
        )

        if list(frame.columns) != expected_columns:
            raise RuntimeError(
                "Unexpected ACORN output columns"
            )

        if len(frame) != Q * repetitions:
            raise RuntimeError(
                "Unexpected number of ACORN results"
            )

        if frame.duplicated(
            ["case_id", "repetition"]
        ).any():
            raise RuntimeError(
                "Duplicate ACORN result records"
            )

        expected_pairs = {
            (q, r)
            for r in range(repetitions)
            for q in range(Q)
        }

        actual_pairs = set(
            zip(
                frame["case_id"],
                frame["repetition"],
            )
        )

        if actual_pairs != expected_pairs:
            raise RuntimeError(
                "Missing or unexpected ACORN result records"
            )

        frame = frame.sort_values(
            ["repetition", "case_id"]
        )

        parsed = []

        for row in frame.itertuples(index=False):

            case_id = int(row.case_id)
            repetition = int(row.repetition)
            latency_ms = float(row.latency_ms)

            if (
                not np.isfinite(latency_ms)
                or latency_ms < 0
            ):
                raise RuntimeError(
                    "Invalid native search latency"
                )

            raw_ids = np.array(
                [
                    getattr(row, name)
                    for name in id_columns
                ],
                dtype=np.int64,
            )

            raw_distances = np.array(
                [
                    getattr(row, name)
                    for name in distance_columns
                ],
                dtype=np.float64,
            )

            valid = raw_ids != -1

            ids = raw_ids[valid]
            distances = raw_distances[valid]

            if int(row.num_results) != len(ids):
                raise RuntimeError(
                    "Incorrect native result count"
                )

            if not np.all(valid[:len(ids)]):
                raise RuntimeError(
                    "Missing-result sentinel before valid ID"
                )

            if (
                np.any(ids < 0)
                or np.any(ids >= self.num_vectors)
            ):
                raise RuntimeError(
                    "ACORN returned invalid database IDs"
                )

            if len(np.unique(ids)) != len(ids):
                raise RuntimeError(
                    "ACORN returned duplicate IDs"
                )

            if not np.all(filter_masks[case_id, ids]):
                raise RuntimeError(
                    "ACORN returned ineligible vectors"
                )

            if (
                not np.isfinite(distances).all()
                or np.any(distances < 0)
            ):
                raise RuntimeError(
                    "ACORN returned invalid distances"
                )

            if np.any(np.diff(distances) < 0):
                raise RuntimeError(
                    "ACORN distances are not sorted"
                )

            if not np.isnan(raw_distances[~valid]).all():
                raise RuntimeError(
                    "Invalid missing-result distances"
                )

            parsed.append(
                TimedSearchResult(
                    case_id=case_id,
                    repetition=repetition,
                    result=SearchResult(
                        ids=ids,
                        distances=distances.astype(
                            np.float32
                        ),
                    ),
                    latency_ms=latency_ms,
                )
            )

        return parsed
