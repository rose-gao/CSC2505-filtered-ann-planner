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
    