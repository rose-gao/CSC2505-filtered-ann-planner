
import numpy as np
import pytest

from src.dataset import load_fvecs, sample_vectors, prepare_query_split



def test_load_fvecs(tmp_path):
    expected = np.array(
        [
            [1.5, 2.5, 3.5],
            [4.5, 5.5, 6.5],
        ],
        dtype="<f4",
    )

    path = tmp_path / "test.fvecs"

    with path.open("wb") as file:
        for vector in expected:
            file.write(
                np.array([3], dtype="<i4").tobytes()
            )
            file.write(vector.tobytes())

    actual = load_fvecs(path, expected_dim=3)

    assert actual.shape == (2, 3)
    np.testing.assert_array_equal(actual, expected)


def test_sample_vectors():
    vectors = np.arange(
        100, dtype=np.float32
    ).reshape(20, 5)

    rng = np.random.default_rng(42)

    sampled, indices = sample_vectors(
        vectors, 10, rng
    )

    assert sampled.shape == (10, 5)
    assert len(np.unique(indices)) == 10
    assert sampled.dtype == np.float32
    assert sampled.flags.c_contiguous

    np.testing.assert_array_equal(
        sampled, vectors[indices]
    )


def test_sampling_reproducibility():
    vectors = np.arange(
        100, dtype=np.float32
    ).reshape(20, 5)

    sample_a, ids_a = sample_vectors(
        vectors, 10, np.random.default_rng(42)
    )

    sample_b, ids_b = sample_vectors(
        vectors, 10, np.random.default_rng(42)
    )

    np.testing.assert_array_equal(ids_a, ids_b)
    np.testing.assert_array_equal(sample_a, sample_b)


def test_invalid_sample_size():
    vectors = np.zeros((5, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        sample_vectors(
            vectors, 6, np.random.default_rng(42)
        )


def test_query_split(tmp_path):
    tuning, evaluation = prepare_query_split(
        num_queries=100,
        output_dir=tmp_path,
    )

    assert len(tuning) == 30
    assert len(evaluation) == 70

    assert len(
        np.intersect1d(tuning, evaluation)
    ) == 0

    np.testing.assert_array_equal(
        np.sort(np.concatenate([tuning, evaluation])),
        np.arange(100),
    )

    assert (tmp_path / "query_split.npz").is_file()


def test_query_split_reproducibility(tmp_path):
    tuning_a, evaluation_a = prepare_query_split(
        100, tmp_path, seed=43
    )

    tuning_b, evaluation_b = prepare_query_split(
        100, tmp_path, seed=43
    )

    np.testing.assert_array_equal(tuning_a, tuning_b)
    np.testing.assert_array_equal(evaluation_a, evaluation_b)
