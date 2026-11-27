
import faiss
import numpy as np

from .base import SearchResult, SearchStrategy


class PostfilterStrategy(SearchStrategy):
    """Filtered ANN search using global HNSW retrieval."""

    def __init__(
        self,
        M: int = 32,
        ef_construction: int = 200,
        ef_search: int = 256,
        candidate_count: int = 200,
    ) -> None:

        parameters = {
            "M": M,
            "ef_construction": ef_construction,
            "ef_search": ef_search,
            "candidate_count": candidate_count,
        }

        for name, value in parameters.items():
            if (
                not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_))
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.candidate_count = int(candidate_count)

        self.index = None
        self.num_vectors = 0
        self.dimension = 0

    def build(self, vectors: np.ndarray) -> None:
        """Construct a global HNSW index."""

        if vectors.ndim != 2:
            raise ValueError("Vectors must be a 2D array")

        if vectors.shape[0] == 0 or vectors.shape[1] == 0:
            raise ValueError("Vectors must be nonempty")

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors must contain finite values")

        vectors = np.ascontiguousarray(
            vectors,
            dtype=np.float32,
        )

        num_vectors, dimension = vectors.shape

        index = faiss.IndexHNSWFlat(
            dimension,
            self.M,
            faiss.METRIC_L2,
        )

        index.hnsw.efConstruction = self.ef_construction
        index.hnsw.efSearch = self.ef_search

        # Add vectors in their original database row order.
        index.add(vectors)

        self.index = index
        self.num_vectors = num_vectors
        self.dimension = dimension

    def set_search_parameters(
        self,
        ef_search: int,
        candidate_count: int,
    ) -> None:
        """Update query-time parameters without rebuilding."""

        parameters = {
            "ef_search": ef_search,
            "candidate_count": candidate_count,
        }

        for name, value in parameters.items():
            if (
                not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_))
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        self.ef_search = int(ef_search)
        self.candidate_count = int(candidate_count)

        if self.index is not None:
            self.index.hnsw.efSearch = self.ef_search

    def search_candidates(
        self,
        query: np.ndarray,
        candidate_count: int | None = None,
    ) -> SearchResult:
        """Retrieve unfiltered approximate nearest neighbors."""

        if self.index is None:
            raise RuntimeError("Strategy has not been built")

        if query.shape != (self.dimension,):
            raise ValueError("Invalid query shape")

        if candidate_count is None:
            candidate_count = self.candidate_count

        if (
            not isinstance(candidate_count, (int, np.integer))
            or isinstance(candidate_count, (bool, np.bool_))
            or candidate_count <= 0
        ):
            raise ValueError(
                "Candidate count must be a positive integer"
            )

        # Do not request more candidates than database vectors.
        candidate_count = min(
            int(candidate_count),
            self.num_vectors,
        )

        query = np.ascontiguousarray(
            query.reshape(1, -1),
            dtype=np.float32,
        )

        distances, ids = self.index.search(
            query,
            candidate_count,
        )

        ids = ids[0]
        distances = distances[0]

        # Remove missing-result sentinels and invalid IDs.
        valid = (
            (ids >= 0)
            & (ids < self.num_vectors)
        )

        return SearchResult(
            ids=ids[valid].astype(np.int64, copy=False),
            distances=distances[valid],
        )

    def search(
        self,
        query: np.ndarray,
        filter_mask: np.ndarray,
        k: int = 10,
    ) -> SearchResult:
        """Retrieve ANN candidates and apply the metadata filter."""

        if self.index is None:
            raise RuntimeError("Strategy has not been built")

        if filter_mask.shape != (self.num_vectors,):
            raise ValueError("Invalid filter mask shape")

        if filter_mask.dtype != np.bool_:
            raise ValueError("Filter mask must be Boolean")

        if (
            not isinstance(k, (int, np.integer))
            or isinstance(k, (bool, np.bool_))
            or k <= 0
        ):
            raise ValueError("k must be a positive integer")

        if self.candidate_count < k:
            raise ValueError(
                "Candidate count must be at least k"
            )

        # Perform global ANN search without metadata filtering.
        candidates = self.search_candidates(query)

        # Apply the filter to retrieved database row IDs.
        eligible = filter_mask[candidates.ids]

        eligible_ids = candidates.ids[eligible]
        eligible_distances = candidates.distances[eligible]

        # Preserve distance ordering and return up to k results.
        return SearchResult(
            ids=eligible_ids[:k],
            distances=eligible_distances[:k],
        )
