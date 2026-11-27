
'''
Read the original SIFT binary files.
Randomly sample 10,000 database vectors and 100 query vectors.
Save the sampled vectors and their original IDs for reproducibility
'''

from pathlib import Path

import numpy as np


def load_fvecs(
    path: str | Path,
    expected_dim: int = 128,
) -> np.ndarray:
    """
    Load vectors from an fvecs binary file. Each vector consists of:
        - One 32-bit integer specifying its dimensionalitys (128).
        - 128 floating-point values, each occupying 32 bits.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    record_size = (expected_dim + 1) * 4
    file_size = path.stat().st_size

    if file_size == 0 or file_size % record_size != 0:
        raise ValueError(f"Invalid fvecs file size: {path}")

    raw = np.memmap(
        path,
        dtype="<i4",
        mode="r",
    )

    records = raw.reshape(-1, expected_dim + 1)

    # Verify the dimension header of every vector.
    if not np.all(records[:, 0] == expected_dim):
        raise ValueError(f"Inconsistent vector dimensions: {path}")

    # Remove dimension headers and reinterpret as floats.
    vectors = records[:, 1:].view("<f4")

    return vectors


def sample_vectors(
    vectors: np.ndarray,
    num_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample vectors without replacement."""

    if not 0 < num_samples <= len(vectors):
        raise ValueError("Invalid sample size")

    indices = rng.choice(
        len(vectors),
        size=num_samples,
        replace=False,
    )

    sampled = np.ascontiguousarray(
        vectors[indices],
        dtype=np.float32,
    )

    return sampled, indices


def prepare_dataset(
    raw_dir: str | Path,
    output_dir: str | Path,
    num_vectors: int = 10000,
    num_queries: int = 100,
    dimension: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Load, sample, and save the SIFT dataset."""

    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    base = load_fvecs(
        raw_dir / "sift_base.fvecs",
        expected_dim=dimension,
    )

    query_pool = load_fvecs(
        raw_dir / "sift_query.fvecs",
        expected_dim=dimension,
    )

    vectors, vector_ids = sample_vectors(
        base, num_vectors, rng
    )

    queries, query_ids = sample_vectors(
        query_pool, num_queries, rng
    )

    np.save(output_dir / "vectors.npy", vectors)
    np.save(output_dir / "queries.npy", queries)

    np.save(
        output_dir / "sampled_vector_ids.npy",
        vector_ids,
    )

    np.save(
        output_dir / "sampled_query_ids.npy",
        query_ids,
    )

    return vectors, queries


def prepare_query_split(
    num_queries: int,
    output_dir: str | Path,
    tuning_fraction: float = 0.30,
    seed: int = 43,
) -> tuple[np.ndarray, np.ndarray]:
    """Create reproducible, disjoint query subsets."""

    if not 0 < tuning_fraction < 1:
        raise ValueError("Invalid tuning fraction")

    num_tuning = int(num_queries * tuning_fraction)

    if not 0 < num_tuning < num_queries:
        raise ValueError("Invalid split size")

    rng = np.random.default_rng(seed)

    shuffled_ids = rng.permutation(num_queries)

    tuning_ids = np.sort(
        shuffled_ids[:num_tuning]
    )

    evaluation_ids = np.sort(
        shuffled_ids[num_tuning:]
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_dir / "query_split.npz",
        tuning=tuning_ids,
        evaluation=evaluation_ids,
    )

    return tuning_ids, evaluation_ids
