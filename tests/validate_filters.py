import numpy as np
import pandas as pd

with np.load("data/processed/filter_masks.npz") as saved:
    masks = {key: saved[key] for key in saved.files}

with np.load("data/processed/ground_truth_ids.npz") as saved:
    gt_ids = {key: saved[key] for key in saved.files}

with np.load("data/processed/ground_truth_distances.npz") as saved:
    gt_distances = {key: saved[key] for key in saved.files}
    
for filter_id, ids in gt_ids.items():
    distances = gt_distances[filter_id]
    mask = masks[filter_id]

    valid_ids = np.all(
        (ids >= 0) & (ids < len(mask))
    )

    eligible = np.all(mask[ids])

    unique = all(
        len(np.unique(row)) == 10
        for row in ids
    )

    sorted_distances = np.all(
        np.diff(distances, axis=1) >= 0
    )

    print(
        filter_id,
        "valid:", valid_ids,
        "eligible:", eligible,
        "unique:", unique,
        "sorted:", sorted_distances,
    )
    
import faiss

vectors = np.load("data/processed/vectors.npy")
queries = np.load("data/processed/queries.npy")

for filter_id, mask in masks.items():

    eligible_ids = np.flatnonzero(mask)

    eligible_vectors = np.ascontiguousarray(
        vectors[eligible_ids]
    )

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(eligible_vectors)

    _, faiss_ids = index.search(queries, 10)

    mapped_ids = eligible_ids[faiss_ids]

    recalls = [
        len(set(a) & set(b)) / 10
        for a, b in zip(
            mapped_ids,
            gt_ids[filter_id],
        )
    ]

    print(
        filter_id,
        "Mean agreement:", np.mean(recalls),
        "Minimum agreement:", np.min(recalls),
    )
    
features = pd.read_csv(
    "data/processed/query_features.csv"
)

print(features.shape)
print(features.head())

print(
    features.groupby("filter_id")[
        "local_selectivity_exact"
    ].agg([
        "mean",
        "std",
        "min",
        "median",
        "max",
    ]).round(4)
)

for selectivity in [0.05, 0.25, 0.75]:

    subset = features[
        features["target_selectivity"] == selectivity
    ]

    uncorr = subset[
        subset["correlation_type"] == "uncorrelated"
    ]["local_selectivity_exact"]

    corr = subset[
        subset["correlation_type"] == "correlated"
    ]["local_selectivity_exact"]

    print(f"\nGlobal selectivity: {selectivity:.0%}")

    print("Uncorrelated std:", uncorr.std())
    print("Correlated std:", corr.std())

    print(
        "Std ratio:",
        corr.std() / uncorr.std(),
    )

    print("Uncorrelated zero-local queries:", (uncorr == 0).sum())
    print("Correlated zero-local queries:", (corr == 0).sum())
    

with np.load("data/processed/filter_masks.npz") as saved:
    masks = {key: saved[key] for key in saved.files}

for filter_id, mask in masks.items():
    print(
        filter_id,
        mask.shape,
        mask.dtype,
        mask.sum(),
        mask.mean(),
    )