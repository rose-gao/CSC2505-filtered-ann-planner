
from pathlib import Path
import os
import subprocess

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BUILD = ROOT / "third_party" / "acorn" / "build"
EXE = BUILD / "acorn_benchmark.exe"
TEST_DIR = BUILD / "benchmark_test"


def main():
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    N = 100
    d = 4
    Q = 4
    k = 5
    repetitions = 5

    # Same simple dataset as the original smoke test.
    vectors = np.zeros((N, d), dtype="<f4")
    vectors[:, 0] = np.arange(N)

    metadata = (
        np.arange(N) % 2
    ).astype("<i4")

    queries = np.zeros((Q, d), dtype="<f4")

    masks = np.zeros((Q, N), dtype=np.uint8)

    # Case 0: all vectors eligible.
    masks[0] = 1

    # Case 1: odd IDs only.
    masks[1] = metadata == 1

    # Case 2: no eligible vectors.
    masks[2] = 0

    # Case 3: fewer than k eligible vectors.
    masks[3, [1, 3]] = 1

    vectors_path = TEST_DIR / "vectors.bin"
    metadata_path = TEST_DIR / "metadata.bin"
    queries_path = TEST_DIR / "queries.bin"
    masks_path = TEST_DIR / "masks.bin"
    output_path = TEST_DIR / "results.csv"

    vectors.tofile(vectors_path)
    metadata.tofile(metadata_path)
    queries.tofile(queries_path)
    masks.tofile(masks_path)

    # Prevent stale results from masking a failed run.
    output_path.unlink(missing_ok=True)

    command = [
        str(EXE),
        str(vectors_path),
        str(metadata_path),
        str(queries_path),
        str(masks_path),
        str(output_path),
        str(N),
        str(d),
        str(Q),
        str(k),
        "16",   # M
        "4",    # gamma
        "16",   # M_beta
        "100",  # ef_search
        "10",   # warmup queries
        str(repetitions),
    ]

    env = os.environ.copy()

    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    # Allow native Windows Python to locate MSYS2 DLLs.
    env["PATH"] = (
        r"C:\msys64\ucrt64\bin"
        + os.pathsep
        + env.get("PATH", "")
    )

    subprocess.run(
        command,
        check=True,
        env=env,
    )

    results = pd.read_csv(output_path)

    assert len(results) == Q * repetitions

    assert not results.duplicated(
        ["case_id", "repetition"]
    ).any()

    assert set(results["case_id"]) == set(range(Q))

    assert set(results["repetition"]) == set(
        range(repetitions)
    )

    assert np.isfinite(results["latency_ms"]).all()
    assert (results["latency_ms"] >= 0).all()

    expected = {
        0: [0, 1, 2, 3, 4],
        1: [1, 3, 5, 7, 9],
        2: [],
        3: [1, 3],
    }

    id_columns = [
        f"id_{i}" for i in range(k)
    ]

    distance_columns = [
        f"distance_{i}" for i in range(k)
    ]

    for _, row in results.iterrows():
        case_id = int(row["case_id"])

        raw_ids = row[id_columns].to_numpy(
            dtype=np.int64
        )

        raw_distances = row[
            distance_columns
        ].to_numpy(dtype=np.float64)

        valid = raw_ids != -1

        ids = raw_ids[valid]
        distances = raw_distances[valid]

        expected_ids = np.array(
            expected[case_id],
            dtype=np.int64,
        )

        assert int(row["num_results"]) == len(ids)

        np.testing.assert_array_equal(
            ids,
            expected_ids,
        )

        np.testing.assert_allclose(
            distances,
            expected_ids.astype(np.float64) ** 2,
            rtol=1e-6,
            atol=1e-6,
        )

        assert np.isnan(
            raw_distances[~valid]
        ).all()

    print("\nBenchmark validation summary:")

    print(
        results.groupby("case_id").agg(
            searches=("latency_ms", "count"),
            mean_latency_ms=("latency_ms", "mean"),
            num_results=("num_results", "mean"),
        )
    )

    print("\nAll executable validation tests passed!")


if __name__ == "__main__":
    main()
