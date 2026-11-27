
import pytest
import numpy as np

from src.filters import (
    generate_uncorrelated_metadata,
    generate_correlated_metadata,
)
from src.filters import (
    generate_filter_mask,
    prepare_filters,
)


def make_clustered_vectors():
    rng = np.random.default_rng(42)

    cluster_a = rng.normal(
        loc=0, scale=0.1, size=(50, 2)
    )

    cluster_b = rng.normal(
        loc=10, scale=0.1, size=(50, 2)
    )

    return np.vstack(
        [cluster_a, cluster_b]
    ).astype(np.float32)


def test_uncorrelated_metadata():
    metadata = generate_uncorrelated_metadata(100)

    assert metadata.shape == (100,)
    assert metadata.dtype == np.int32

    np.testing.assert_array_equal(
        np.sort(metadata),
        np.arange(100),
    )


def test_uncorrelated_reproducibility():
    metadata_a = generate_uncorrelated_metadata(100, seed=42)
    metadata_b = generate_uncorrelated_metadata(100, seed=42)

    np.testing.assert_array_equal(metadata_a, metadata_b)


def test_correlated_metadata():
    vectors = make_clustered_vectors()

    metadata, labels = generate_correlated_metadata(
        vectors,
        num_clusters=2,
    )

    assert metadata.shape == (100,)
    assert labels.shape == (100,)
    assert metadata.dtype == np.int32
    assert len(np.unique(labels)) == 2

    np.testing.assert_array_equal(
        np.sort(metadata),
        np.arange(100),
    )


def test_correlated_cluster_contiguity():
    vectors = make_clustered_vectors()

    metadata, labels = generate_correlated_metadata(
        vectors,
        num_clusters=2,
    )

    for cluster_id in np.unique(labels):
        attributes = np.sort(
            metadata[labels == cluster_id]
        )

        expected = np.arange(
            attributes[0],
            attributes[0] + len(attributes),
        )

        np.testing.assert_array_equal(
            attributes,
            expected,
        )


def test_correlated_reproducibility():
    vectors = make_clustered_vectors()

    metadata_a, labels_a = generate_correlated_metadata(
        vectors,
        num_clusters=2,
        seed=42,
    )

    metadata_b, labels_b = generate_correlated_metadata(
        vectors,
        num_clusters=2,
        seed=42,
    )

    np.testing.assert_array_equal(metadata_a, metadata_b)
    np.testing.assert_array_equal(labels_a, labels_b)


@pytest.mark.parametrize(
    "selectivity, expected_count",
    [
        (0.05, 5),
        (0.25, 25),
        (0.75, 75),
    ],
)
def test_filter_selectivity(selectivity, expected_count):
    metadata = generate_uncorrelated_metadata(100)

    mask, threshold = generate_filter_mask(
        metadata, selectivity
    )

    assert mask.shape == (100,)
    assert mask.dtype == np.bool_
    assert mask.sum() == expected_count
    assert threshold == expected_count


def test_filter_predicate():
    metadata = np.array([6, 2, 0, 7, 4, 1, 5, 3])

    mask, threshold = generate_filter_mask(
        metadata, 0.375
    )

    expected = np.array([
        False, True, True, False,
        False, True, False, False,
    ])

    assert threshold == 3
    np.testing.assert_array_equal(mask, expected)


def test_nested_filters():
    metadata = generate_uncorrelated_metadata(100)

    mask_005, _ = generate_filter_mask(metadata, 0.05)
    mask_025, _ = generate_filter_mask(metadata, 0.25)
    mask_075, _ = generate_filter_mask(metadata, 0.75)

    assert np.all(mask_025[mask_005])
    assert np.all(mask_075[mask_025])


@pytest.mark.parametrize("selectivity", [-0.1, 0, 1.1])
def test_invalid_selectivity(selectivity):
    metadata = np.arange(100)

    with pytest.raises(ValueError):
        generate_filter_mask(metadata, selectivity)


def test_prepare_filters(tmp_path):
    uncorr = generate_uncorrelated_metadata(100)
    corr = np.arange(100, dtype=np.int32)

    masks = prepare_filters(
        uncorrelated=uncorr,
        correlated=corr,
        selectivities=[0.05, 0.25, 0.75],
        output_dir=tmp_path,
    )

    expected_ids = {
        "uncorr_005",
        "uncorr_025",
        "uncorr_075",
        "corr_005",
        "corr_025",
        "corr_075",
    }

    assert set(masks) == expected_ids

    with np.load(tmp_path / "filter_masks.npz") as saved:
        assert set(saved.files) == expected_ids

        for filter_id in expected_ids:
            np.testing.assert_array_equal(
                saved[filter_id],
                masks[filter_id],
            )
