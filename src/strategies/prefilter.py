import numpy as np

from .base import SearchResult, SearchStrategy


class PrefilterStrategy(SearchStrategy):
    """Exact filtered nearest-neighbor search using NumPy."""

    def __init__(self) -> None:
        self.vectors: np.ndarray | None = None

    def build(self, vectors: np.ndarray) -> None:
        """Store the database vectors for exact search."""

        if vectors.ndim != 2:
            raise ValueError("Vectors must be a 2D array")

        if vectors.shape[0] == 0 or vectors.shape[1] == 0:
            raise ValueError("Vectors must be nonempty")

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors must contain finite values")

        self.vectors = np.ascontiguousarray(
            vectors,
            dtype=np.float32,
        )

    def search(
        self,
        query: np.ndarray,
        filter_mask: np.ndarray,
        k: int = 10,
    ) -> SearchResult:
        """Return up to k exact nearest eligible vectors."""

        if self.vectors is None:
            raise RuntimeError("Strategy has not been built")

        num_vectors, dimension = self.vectors.shape

        if query.shape != (dimension,):
            raise ValueError("Invalid query shape")

        if filter_mask.shape != (num_vectors,):
            raise ValueError("Invalid filter mask shape")

        if filter_mask.dtype != np.bool_:
            raise ValueError("Filter mask must be Boolean")

        if (
            not isinstance(k, (int, np.integer))
            or isinstance(k, (bool, np.bool_))
            or k <= 0
        ):
            raise ValueError("k must be a positive integer")

        query = np.asarray(query, dtype=np.float32)

        # Identify eligible database row IDs.
        eligible_ids = np.flatnonzero(
            filter_mask
        ).astype(np.int64, copy=False)

        # Handle filters with no eligible vectors.
        if len(eligible_ids) == 0:
            return SearchResult(
                ids=np.empty(0, dtype=np.int64),
                distances=np.empty(0, dtype=np.float32),
            )

        # Extract only vectors satisfying the filter.
        eligible_vectors = self.vectors[eligible_ids]

        # Compute squared L2 distances.
        differences = eligible_vectors - query

        distances = np.sum(
            differences * differences,
            axis=1,
        )

        # Stable sorting breaks distance ties by row ID.
        order = np.argsort(
            distances,
            kind="stable",
        )

        top_indices = order[:k]

        return SearchResult(
            ids=eligible_ids[top_indices],
            distances=distances[top_indices],
        )