import numpy as np

uncorr = np.load("data/processed/metadata_uncorrelated.npy")
corr = np.load("data/processed/metadata_correlated.npy")
labels = np.load("data/processed/cluster_labels.npy")

print("Uncorrelated range:", uncorr.min(), uncorr.max())
print("Correlated range:", corr.min(), corr.max())

print("Uncorrelated unique values:", len(np.unique(uncorr)))
print("Correlated unique values:", len(np.unique(corr)))

print("Uncorrelated mean:", uncorr.mean())
print("Correlated mean:", corr.mean())

print("Number of clusters:", len(np.unique(labels)))
print("Cluster sizes:", np.bincount(labels))

print("First 10 uncorrelated attributes:", uncorr[:10])
print("First 10 correlated attributes:", corr[:10])

import faiss

vectors = np.load("data/processed/vectors.npy")
queries = np.load("data/processed/queries.npy")

index = faiss.IndexFlatL2(vectors.shape[1])
index.add(vectors)

_, neighbor_ids = index.search(queries, 100)


def mean_neighbor_attribute_gap(metadata, neighbor_ids):
    attributes = metadata[neighbor_ids].astype(np.float64)

    differences = np.abs(
        attributes[:, :, None] - attributes[:, None, :]
    )

    i, j = np.triu_indices(
        attributes.shape[1], k=1
    )

    return differences[:, i, j].mean()


uncorr_gap = mean_neighbor_attribute_gap(
    uncorr, neighbor_ids
)

corr_gap = mean_neighbor_attribute_gap(
    corr, neighbor_ids
)

print("Uncorrelated attribute gap:", uncorr_gap)
print("Correlated attribute gap:", corr_gap)
print("Gap ratio:", corr_gap / uncorr_gap)