
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


def generate_uncorrelated_metadata(
    num_vectors: int,
    seed: int = 42,
) -> np.ndarray:
    """Assign attributes independently of vector position."""

    if num_vectors <= 0:
        raise ValueError("Number of vectors must be positive")

    rng = np.random.default_rng(seed)

    metadata = rng.permutation(num_vectors)

    return metadata.astype(np.int32)


def generate_correlated_metadata(
    vectors: np.ndarray,
    num_clusters: int = 20,
    seed: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign consecutive attributes to clustered vectors."""

    if vectors.ndim != 2:
        raise ValueError("Vectors must be a 2D array")

    num_vectors = len(vectors)

    if not 1 <= num_clusters <= num_vectors:
        raise ValueError("Invalid number of clusters")

    rng = np.random.default_rng(seed)

    # Cluster vectors using their spatial similarity.
    kmeans = KMeans(
        n_clusters=num_clusters,
        random_state=seed,
        n_init=n_init,
        max_iter=max_iter,
    )

    labels = kmeans.fit_predict(vectors)

    # Randomize the order of the clusters.
    cluster_order = rng.permutation(num_clusters)

    metadata = np.empty(num_vectors, dtype=np.int32)

    next_attribute = 0

    for cluster_id in cluster_order:

        # Find all vectors belonging to this cluster.
        member_ids = np.flatnonzero(labels == cluster_id)

        # Randomize attribute assignment within the cluster.
        member_ids = rng.permutation(member_ids)

        cluster_size = len(member_ids)

        metadata[member_ids] = np.arange(
            next_attribute,
            next_attribute + cluster_size,
            dtype=np.int32,
        )

        next_attribute += cluster_size

    return metadata, labels.astype(np.int32)


def prepare_metadata(
    vectors: np.ndarray,
    output_dir: str | Path,
    num_clusters: int = 20,
    seed: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate and save both metadata distributions."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    uncorrelated = generate_uncorrelated_metadata(
        num_vectors=len(vectors),
        seed=seed,
    )

    correlated, cluster_labels = generate_correlated_metadata(
        vectors=vectors,
        num_clusters=num_clusters,
        seed=seed,
        n_init=n_init,
        max_iter=max_iter,
    )

    np.save(
        output_dir / "metadata_uncorrelated.npy",
        uncorrelated,
    )

    np.save(
        output_dir / "metadata_correlated.npy",
        correlated,
    )

    np.save(
        output_dir / "cluster_labels.npy",
        cluster_labels,
    )

    return uncorrelated, correlated, cluster_labels


def generate_filter_mask(
    metadata: np.ndarray,
    selectivity: float,
) -> tuple[np.ndarray, int]:
    """Generate a Boolean filter mask for rank-based metadata."""

    if metadata.ndim != 1 or len(metadata) == 0:
        raise ValueError("Metadata must be a nonempty 1D array")

    if not 0 < selectivity <= 1:
        raise ValueError("Selectivity must be in (0, 1]")

    threshold = int(selectivity * len(metadata))

    mask = metadata < threshold

    return mask, threshold


def prepare_filters(
    uncorrelated: np.ndarray,
    correlated: np.ndarray,
    selectivities: list[float],
    output_dir: str | Path,
) -> dict[str, np.ndarray]:
    """Generate and save all experimental filter masks."""

    if uncorrelated.shape != correlated.shape:
        raise ValueError("Metadata arrays must have equal shapes")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    masks = {}

    distributions = {
        "uncorr": uncorrelated,
        "corr": correlated,
    }

    for prefix, metadata in distributions.items():

        for selectivity in selectivities:

            filter_id = (
                f"{prefix}_{round(selectivity * 100):03d}"
            )

            if filter_id in masks:
                raise ValueError(f"Duplicate filter ID: {filter_id}")

            mask, threshold = generate_filter_mask(
                metadata,
                selectivity,
            )

            if mask.sum() != threshold:
                raise ValueError(
                    f"Unexpected eligible count: {filter_id}"
                )

            masks[filter_id] = mask

    np.savez(
        output_dir / "filter_masks.npz",
        **masks,
    )

    return masks

