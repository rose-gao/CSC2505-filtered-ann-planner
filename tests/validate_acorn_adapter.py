
import numpy as np

from src.strategies.acorn import ACORNStrategy
from src.strategies.base import SearchResult


def main():

    N = 100
    d = 4
    Q = 4
    k = 5
    repetitions = 5

    # Synthetic database.
    vectors = np.zeros(
        (N, d),
        dtype=np.float32,
    )

    vectors[:, 0] = np.arange(N)

    metadata = (
        np.arange(N) % 2
    ).astype(np.int32)

    queries = np.zeros(
        (Q, d),
        dtype=np.float32,
    )

    masks = np.zeros(
        (Q, N),
        dtype=bool,
    )

    masks[0] = True
    masks[1] = metadata == 1
    masks[2] = False
    masks[3, [1, 3]] = True

    # Construct the Python adapter.
    strategy = ACORNStrategy(
        metadata=metadata,
        M=16,
        gamma=4,
        M_beta=16,
        ef_search=100,
    )

    strategy.build(vectors)

    print("ACORN adapter initialized.")

    # Execute the native benchmark.
    results = strategy.search_batch(
        queries=queries,
        filter_masks=masks,
        k=k,
        warmup_queries=10,
        repetitions=repetitions,
    )

    assert len(results) == Q * repetitions

    expected = {
        0: [0, 1, 2, 3, 4],
        1: [1, 3, 5, 7, 9],
        2: [],
        3: [1, 3],
    }

    observed_pairs = set()

    for item in results:

        pair = (
            item.case_id,
            item.repetition,
        )

        assert pair not in observed_pairs
        observed_pairs.add(pair)

        assert isinstance(
            item.result,
            SearchResult,
        )

        expected_ids = np.array(
            expected[item.case_id],
            dtype=np.int64,
        )

        expected_distances = (
            expected_ids.astype(np.float32) ** 2
        )

        np.testing.assert_array_equal(
            item.result.ids,
            expected_ids,
        )

        np.testing.assert_allclose(
            item.result.distances,
            expected_distances,
            rtol=1e-6,
            atol=1e-6,
        )

        assert item.result.ids.dtype == np.int64

        assert (
            item.result.distances.dtype
            == np.float32
        )

        assert np.isfinite(item.latency_ms)
        assert item.latency_ms >= 0

    print(f"Validated results: {len(results)}")

    print("\nAdapter validation summary:")

    for case_id in range(Q):

        case_results = [
            item
            for item in results
            if item.case_id == case_id
        ]

        mean_latency = np.mean([
            item.latency_ms
            for item in case_results
        ])

        print(
            f"Case {case_id}: "
            f"{len(case_results)} searches, "
            f"{len(case_results[0].result.ids)} results, "
            f"mean latency={mean_latency:.5f} ms"
        )

    print("\nAll ACORN adapter validation tests passed!")


if __name__ == "__main__":
    main()
