
from pathlib import Path

import yaml

from src.dataset import prepare_dataset, prepare_query_split
from src.reproducibility import write_manifest
from src.filters import prepare_metadata, prepare_filters
from src.ground_truth import prepare_ground_truth, save_workload_summary
from src.reproducibility import write_manifest

ROOT = Path(__file__).resolve().parents[1]


def main():
    config_path = ROOT / "configs" / "experiment.yaml"
    
    # get 10,000 randomly sampled vectors and 100 queries from the SIFT dataset
    with config_path.open("r") as file:
        config = yaml.safe_load(file)

    dataset_config = config["dataset"]

    vectors, queries = prepare_dataset(
        raw_dir=ROOT / "data" / "raw" / "sift",
        output_dir=ROOT / "data" / "processed",
        num_vectors=dataset_config["num_vectors"],
        num_queries=dataset_config["num_queries"],
        dimension=dataset_config["dimension"],
        seed=config["experiment"]["seed"],
    )

    print("Dataset preparation complete.")
    print(f"Vectors: {vectors.shape}")
    print(f"Queries: {queries.shape}")
    print(f"Vector dtype: {vectors.dtype}")
    print(f"Query dtype: {queries.dtype}")
    
    
    # generate two metadata distributions: uncorrelated and correlated (same global selectivity but different local selectivities)
    metadata_config = config["metadata"]

    uncorrelated, correlated, cluster_labels = prepare_metadata(
        vectors=vectors,
        output_dir=ROOT / "data" / "processed",
        num_clusters=metadata_config["num_clusters"],
        seed=config["experiment"]["seed"],
        n_init=metadata_config["kmeans_n_init"],
        max_iter=metadata_config["kmeans_max_iter"],
    )

    print("\nMetadata preparation complete.")
    print(f"Uncorrelated metadata: {uncorrelated.shape}")
    print(f"Correlated metadata: {correlated.shape}")
    print(f"Cluster labels: {cluster_labels.shape}")
    
    # generate filter masks for each metadata distribution at various selectivities. Each mask is boolean array indicating which vectors are eligible for search.
    masks = prepare_filters(
        uncorrelated=uncorrelated,
        correlated=correlated,
        selectivities=config["filters"]["selectivities"],
        output_dir=ROOT / "data" / "processed",
    )

    print("\nFilter preparation complete.")

    for filter_id, mask in masks.items():
        print(
            f"{filter_id}: "
            f"{mask.sum()} eligible vectors, "
            f"selectivity={mask.mean():.2%}"
        )

    # compute ground truth for each filter mask and local selectivity for each query 
    search_config = config["search"]

    (
        ground_truth_ids,
        ground_truth_distances,
        local_neighbors,
        query_features,
    ) = prepare_ground_truth(
        vectors=vectors,
        queries=queries,
        masks=masks,
        output_dir=ROOT / "data" / "processed",
        k=search_config["k"],
        neighborhood_size=search_config[
            "local_neighborhood_size"
        ],
    )

    print("\nGround truth preparation complete.")

    for filter_id, ids in ground_truth_ids.items():
        print(f"{filter_id}: {ids.shape}")

    print(f"Local neighbors: {local_neighbors.shape}")
    print(f"Query features: {query_features.shape}")

    print("\nLocal selectivity summary:")

    summary = query_features.groupby("filter_id")[
        "local_selectivity_exact"
    ].agg(["mean", "std", "min", "median", "max"])

    print(summary.round(4))
    
    save_workload_summary(
        query_features=query_features,
        output_dir=ROOT / "results" / "summaries",
    )
    
    # save a manifest of all processed files for reproducibility
    evaluation_config = config["evaluation"]

    tuning_ids, evaluation_ids = prepare_query_split(
        num_queries=len(queries),
        output_dir=ROOT / "data" / "processed",
        tuning_fraction=evaluation_config["tuning_fraction"],
        seed=evaluation_config["split_seed"],
    )

    print("\nQuery split complete.")
    print(f"Tuning queries: {len(tuning_ids)}")
    print(f"Evaluation queries: {len(evaluation_ids)}")

    manifest = write_manifest(
        config=config,
        raw_dir=ROOT / "data" / "raw" / "sift",
        processed_dir=ROOT / "data" / "processed",
    )

    print("\nReproducibility manifest saved.")
    print(
        "Processed files recorded:",
        len(manifest["processed_files"]),
    )

    print("\nData preparation pipeline complete.")



if __name__ == "__main__":
    main()
